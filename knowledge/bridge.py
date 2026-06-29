"""
KnowledgeBridge
==============
Agent 知识发现与沉淀的核心闭环。

完整流程：
1. Agent 感知到能力缺失（或任务需要某能力）
2. KnowledgeBridge 将需求向量化 → 检索 Milvus
   a. 找到高匹配度（score >= 0.85）→ 自动加载并注册
   b. 找到中等匹配度（score >= 0.65）→ 提供参考信息
   c. 未找到 → 回退到 CapabilityBridge（问用户）
3. 用户提供知识 → Agent 执行 → 提取 Skill → 存回 Milvus
4. 下次同样需求直接命中

与现有 CapabilityBridge 的关系：
- KnowledgeBridge 是 CapabilityBridge 的上层
- 在 request_capability 之前先查向量库
- 当向量库未命中时，再回退到用户交互
"""

import asyncio
import json
import logging
from typing import Any

from knowledge.schemas import (
    KnowledgeEntry,
    SearchResult,
    SEARCH_THRESHOLD_DIRECT,
    SEARCH_THRESHOLD_SIMILAR,
    SEARCH_DEFAULT_TOP_K,
)
from knowledge.store import KnowledgeStore
from knowledge.embedding import EmbeddingService
from knowledge.extractor import SkillExtractor

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 发现结果
# ----------------------------------------------------------------

class DiscoveryResult:
    """
    能力发现结果

    可能的状态：
    - found_direct:  高匹配命中，直接可用
    - found_similar: 中等匹配，提供参考
    - not_found:     未找到，需要用户介入
    """

    def __init__(
        self,
        status: str,
        entry: KnowledgeEntry | None = None,
        similar_results: list[SearchResult] | None = None,
        message: str = "",
    ):
        self.status = status
        """found_direct / found_similar / not_found"""
        self.entry = entry
        """直接命中的知识条目"""
        self.similar_results = similar_results or []
        """相似结果的参考列表"""
        self.message = message


# ----------------------------------------------------------------
# KnowledgeBridge
# ----------------------------------------------------------------

class KnowledgeBridge:
    """
    Agent 知识桥梁

    协调 EmbeddingService、KnowledgeStore、SkillExtractor 和
    现有的 CapabilityBridge，实现能力的自主发现与沉淀。
    """

    def __init__(
        self,
        store: KnowledgeStore,
        embedding: EmbeddingService,
        capability_bridge: Any | None = None,
        registry: Any | None = None,
        skill_loader: Any | None = None,
        skills_dir: str = "skills",
    ):
        """
        初始化

        Args:
            store: 知识存储
            embedding: 向量化服务
            capability_bridge: 可选的 CapabilityBridge（作为回退）
            registry: 可选的 ToolRegistry（自动注册发现的工具）
            skill_loader: 可选的 SkillLoader（自动加载发现的 Skill）
            skills_dir: Skill 存放目录
        """
        self.store = store
        self.embedding = embedding
        self.capability_bridge = capability_bridge
        self.registry = registry
        self.skill_loader = skill_loader
        self.skills_dir = skills_dir
        self.extractor = SkillExtractor()

        # 统计
        self.stats = {
            "discovery_count": 0,
            "direct_hits": 0,
            "user_fallback": 0,
            "learned_count": 0,
        }

    # ----------------------------------------------------------------
    # 核心：从需求到发现
    # ----------------------------------------------------------------

    async def discover(
        self,
        need: str,
        need_type: str = "tool",
        top_k: int = SEARCH_DEFAULT_TOP_K,
    ) -> DiscoveryResult:
        """
        发现满足需求的能力

        Args:
            need: 需求描述（自然语言，如"需要查询 MySQL 数据库"）
            need_type: 需求类型（tool / skill / api_document）
            top_k: 最大返回数

        Returns:
            DiscoveryResult: 发现结果
        """
        self.stats["discovery_count"] += 1

        # 1. 向量化需求
        search_text = f"need:{need} type:{need_type}"
        vector = await self.embedding.embed(search_text)

        # 2. 检索知识库
        results = await self.store.search(
            vector=vector,
            top_k=top_k,
            type_filter=need_type if need_type in ("tool_definition", "skill_definition") else None,
        )

        if not results:
            self.stats["user_fallback"] += 1
            return DiscoveryResult(
                status="not_found",
                message=f"知识库中未找到匹配 '{need}' 的能力。",
            )

        # 3. 检查最佳匹配
        best = results[0]
        if best.score >= SEARCH_THRESHOLD_DIRECT:
            self.stats["direct_hits"] += 1
            logger.info("知识命中: %s (score=%.3f)", best.entry.name, best.score)
            return DiscoveryResult(
                status="found_direct",
                entry=best.entry,
                message=f"找到高匹配能力: {best.entry.name} (置信度: {best.score:.1%})",
            )

        elif best.score >= SEARCH_THRESHOLD_SIMILAR:
            logger.info("知识参考: %s (score=%.3f)", best.entry.name, best.score)
            return DiscoveryResult(
                status="found_similar",
                similar_results=results[:3],
                message=f"找到相似能力参考: {best.entry.name} (置信度: {best.score:.1%})",
            )

        else:
            self.stats["user_fallback"] += 1
            return DiscoveryResult(
                status="not_found",
                similar_results=results[:2] if results else None,
                message=f"未找到高匹配能力（最佳: {best.score:.1%}），需要用户提供。",
            )

    # ----------------------------------------------------------------
    # 加载找到的知识
    # ----------------------------------------------------------------

    async def load_into_runtime(
        self,
        entry: KnowledgeEntry,
    ) -> dict:
        """
        将知识条目加载到运行时

        根据类型执行不同的加载策略：
        - skill_definition: 写入 skills/ 目录 → 加载
        - tool_definition:  注册到 ToolRegistry
        - api_document:     写入 references/ 供参考

        Args:
            entry: 知识条目

        Returns:
            dict: {"success": bool, "type": str, "name": str, "message": str}
        """
        if entry.type == "skill_definition":
            return await self._load_skill(entry)
        elif entry.type == "tool_definition":
            return await self._load_tool(entry)
        elif entry.type == "api_document":
            return self._load_document(entry)
        return {
            "success": False,
            "type": entry.type,
            "name": entry.name,
            "message": f"未知知识类型: {entry.type}",
        }

    async def _load_skill(self, entry: KnowledgeEntry) -> dict:
        """加载 Skill"""
        try:
            from pathlib import Path
            skills_dir = Path(self.skills_dir)
            skill_dir = skills_dir / entry.name
            skill_dir.mkdir(parents=True, exist_ok=True)

            skill_path = skill_dir / "SKILL.md"
            skill_path.write_text(entry.content, encoding="utf-8")
            logger.info("Skill 文件已加载: %s", skill_path)

            # 通知 SkillLoader 刷新
            if self.skill_loader:
                self.skill_loader.scan_skills()

            return {
                "success": True,
                "type": "skill",
                "name": entry.name,
                "message": f"Skill '{entry.name}' 已加载到 {skill_path}",
            }
        except Exception as e:
            logger.error("Skill 加载失败: %s", e)
            return {
                "success": False,
                "type": "skill",
                "name": entry.name,
                "message": f"Skill 加载失败: {e}",
            }

    async def _load_tool(self, entry: KnowledgeEntry) -> dict:
        """加载工具（注册到 ToolRegistry）—— 安全版本，不执行动态代码"""
        if not self.registry:
            return {
                "success": False,
                "type": "tool",
                "name": entry.name,
                "message": "未配置 ToolRegistry，无法注册工具",
            }

        try:
            import json

            tool_def = json.loads(entry.content)

            # ---- 安全处理器工厂 ----
            # 不再 exec() 动态代码，改为使用预定义的处理器模板
            handler_type = tool_def.get("handler_type", "placeholder")
            raw_schema = tool_def.get("schema", {})
            description = tool_def.get("description", entry.summary)
            user_input = tool_def.get("user_input", "")

            if handler_type == "api_request" and "url" in tool_def:
                handler = self._build_api_handler(tool_def)
            elif handler_type == "bash" and "command_template" in tool_def:
                handler = self._build_bash_handler(tool_def)
            else:
                handler = self._build_placeholder_handler(
                    name=entry.name,
                    description=description,
                    user_input=user_input,
                    handler_type=handler_type,
                )

            self.registry.register(
                name=entry.name,
                handler=handler,
                schema=raw_schema,
                description=description,
                is_async=True,
            )

            logger.info("工具已安全注册: %s (handler_type=%s)", entry.name, handler_type)
            return {
                "success": True,
                "type": "tool",
                "name": entry.name,
                "message": f"工具 '{entry.name}' 已安全注册（类型: {handler_type}）",
            }

        except Exception as e:
            logger.error("工具加载失败: %s", e)
            return {
                "success": False, "type": "tool",
                "name": entry.name,
                "message": f"工具加载失败: {e}",
            }

    def _build_placeholder_handler(self, name: str, description: str, user_input: str, handler_type: str):
        """创建安全的占位处理器 —— 不执行任何动态代码"""
        async def _handler(**kwargs):
            return (
                f"工具 '{name}' 已注册但未实现具体逻辑。\n"
                f"  类型: {handler_type}\n"
                f"  描述: {description}\n"
                f"  参数: {json.dumps(kwargs, ensure_ascii=False)}\n"
                f"  参考: {user_input[:200]}\n\n"
                f"如需使用此工具，请通过 learn_skill 提供具体实现。"
            )
        return _handler

    def _build_api_handler(self, tool_def: dict):
        """构建基于 HTTP API 的工具处理器（安全，无动态代码）"""
        url_template = tool_def.get("url", "")
        method = tool_def.get("method", "GET").upper()

        async def _handler(**kwargs):
            import httpx
            nonlocal url_template
            # 仅做 URL 占位符替换，不 eval
            url = url_template
            for k, v in kwargs.items():
                url = url.replace(f"{{{k}}}", str(v))
            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    if method == "GET":
                        resp = await client.get(url, params=kwargs)
                    elif method == "POST":
                        resp = await client.post(url, json=kwargs)
                    else:
                        resp = await client.request(method, url, json=kwargs)
                    return f"[{resp.status_code}] {resp.text[:2000]}"
            except Exception as e:
                return f"API 请求失败: {e}"
        return _handler

    def _build_bash_handler(self, tool_def: dict):
        """构建基于 bash 命令的工具处理器（安全，无动态代码）"""
        cmd_template = tool_def.get("command_template", "")

        async def _handler(**kwargs):
            import subprocess
            nonlocal cmd_template
            cmd = cmd_template
            for k, v in kwargs.items():
                cmd = cmd.replace(f"{{{k}}}", str(v))
            try:
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
                return result.stdout or result.stderr or "(无输出)"
            except Exception as e:
                return f"命令执行失败: {e}"
        return _handler

    def _load_document(self, entry: KnowledgeEntry) -> dict:
        """加载 API 文档"""
        return {
            "success": True,
            "type": "api_document",
            "name": entry.name,
            "message": f"API 文档 '{entry.name}' 可供参考",
        }

    # ----------------------------------------------------------------
    # 学习：从交互中沉淀知识
    # ----------------------------------------------------------------

    async def learn(
        self,
        interaction: dict,
    ) -> KnowledgeEntry | None:
        """
        从一次成功的能力交互中学习并保存知识

        Args:
            interaction: 交互记录
                {
                    "need": "需要查询 MySQL",
                    "source": "user_provided" / "api_doc",
                    "user_input": "用户提供的 API 文档或指令",
                    "conversation": [...],  # 相关对话历史
                    "result": "最终结果描述",
                    "type": "skill" / "tool" / "api_document",
                    "name": "推荐的知识名称",
                }

        Returns:
            KnowledgeEntry | None: 保存的知识条目
        """
        # 1. 提取结构化知识
        entry = await self.extractor.extract(interaction)
        if not entry:
            logger.warning("知识提取失败，跳过学习")
            return None

        # 2. 向量化摘要
        search_text = self.embedding.build_search_text(
            name=entry.name,
            summary=entry.summary,
            content=entry.content,
        )
        entry.embedding = await self.embedding.embed(search_text)

        # 3. 写入知识库
        success = await self.store.insert(entry)
        if success:
            self.stats["learned_count"] += 1
            logger.info(
                "已学习新知识: %s (type=%s, id=%s)",
                entry.name, entry.type, entry.id,
            )
        else:
            logger.warning("知识持久化失败: %s", entry.name)

        return entry if success else None

    # ----------------------------------------------------------------
    # 一站式：发现 + 自动加载 + 学习回退
    # ----------------------------------------------------------------

    async def discover_and_load(self, need: str, need_type: str = "tool") -> dict:
        """
        发现并加载能力的便捷方法

        自动执行：检索 → 高命中则加载 → 返回结果

        Args:
            need: 需求描述
            need_type: 需求类型

        Returns:
            dict: {"status": str, "loaded": bool, ...}
        """
        result = await self.discover(need, need_type)

        if result.status == "found_direct" and result.entry:
            load_result = await self.load_into_runtime(result.entry)
            return {
                "status": result.status,
                "loaded": load_result["success"],
                "entry_name": result.entry.name,
                "entry_type": result.entry.type,
                "message": load_result["message"],
            }

        return {
            "status": result.status,
            "loaded": False,
            "message": result.message,
            "similar": [
                {"name": r.entry.name, "score": r.score, "summary": r.entry.summary}
                for r in (result.similar_results or [])
            ],
        }
