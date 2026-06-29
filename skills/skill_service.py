"""
Skill Service — 四阶段加载
========================
实现 Skill 的渐进式加载机制：

Phase 1 **Advertise**：将技能摘要注入 system prompt（约 100 tokens/skill）
Phase 2 **Load**：LLM 调用 load_skill → 返回完整指令 + 注入 MCP 工具
Phase 3 **Read**：按需读取 references/ 下的资源文件（路径安全检查）
Phase 4 **Execute**：运行 scripts/ 下的脚本（30s 超时）
"""

import asyncio
import logging
import shlex
import subprocess
from pathlib import Path
from typing import Any, Protocol

from skills.skill_loader import SkillLoader, Skill

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# MCP Service 协议
# ----------------------------------------------------------------

class McpService(Protocol):
    """
    MCP 服务接口协议

    定义 SkillService 所需的 MCP 工具获取方法。
    实际 MCP 服务需实现此协议。
    """

    async def get_tools(self, server_names: list[str]) -> list[dict[str, Any]]:
        """
        获取指定 MCP 服务器的工具列表

        Args:
            server_names: MCP 服务器名列表

        Returns:
            list[dict]: 工具定义列表（OpenAI 格式）
        """
        ...

    async def get_all_tools(self) -> list[dict[str, Any]]:
        """
        获取所有可用 MCP 工具

        Returns:
            list[dict]: 工具定义列表
        """
        ...


class MockMcpService:
    """
    模拟 MCP 服务（用于测试）

    返回预定义的工具列表。
    """

    def __init__(self, predefined_tools: list[dict] | None = None):
        self.predefined_tools = predefined_tools or [
            {
                "type": "function",
                "function": {
                    "name": "filesystem_read",
                    "description": "读取文件",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "filesystem_write",
                    "description": "写入文件",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
                },
            },
        ]
        self.loaded_servers: list[str] = []

    async def get_tools(self, server_names: list[str]) -> list[dict[str, Any]]:
        """返回预定义工具"""
        self.loaded_servers.extend(server_names)
        return list(self.predefined_tools)

    async def get_all_tools(self) -> list[dict[str, Any]]:
        """返回所有预定义工具"""
        return list(self.predefined_tools)


# ----------------------------------------------------------------
# Skill Service
# ----------------------------------------------------------------

class SkillService:
    """
    技能服务 —— 四阶段加载

    管理所有技能的声明、加载、资源读取和脚本执行。
    """

    ADV_HEADER = "## 可用技能\n"
    ADV_TEMPLATE = "- {summary}"

    def __init__(
        self,
        loader: SkillLoader | None = None,
        mcp_service: McpService | Any = None,
        skills_dir: str | Path = "skills",
    ):
        """
        初始化 SkillService

        Args:
            loader: SkillLoader 实例（不传则自动创建）
            mcp_service: MCP 服务实例（可选）
            skills_dir: 技能根目录
        """
        self.loader = loader or SkillLoader(skills_dir=skills_dir)
        self.mcp_service = mcp_service
        self.skills_dir = Path(skills_dir)

        # 已加载的技能缓存
        self._all_skills: list[Skill] | None = None
        self._loaded_skills: dict[str, Skill] = {}

    # ----------------------------------------------------------------
    # Phase 1: Advertise
    # ----------------------------------------------------------------

    def advertise(self) -> str:
        """
        Phase 1: 生成技能广告摘要

        扫描所有技能，生成简洁的摘要文本用于注入 system prompt。
        每个技能约 100 tokens。

        Returns:
            str: 技能广告文本（空字符串表示无技能）
        """
        skills = self._get_all_skills()
        if not skills:
            return ""

        lines = [self.ADV_HEADER]
        for skill in skills:
            summary = (
                f"- {skill.name}: {skill.description[:120]}"
                f"{' [references]' if skill.has_references else ''}"
                f"{' [scripts]' if skill.has_scripts else ''}"
            )
            lines.append(summary)

        lines.append("\n使用 `load_skill` 工具加载技能以获取完整指令。")
        return "\n".join(lines)

    def advertise_compact(self, max_skills: int = 5) -> str:
        """
        紧凑广告（限制技能数，用于受限上下文）

        Args:
            max_skills: 最大展示技能数

        Returns:
            str: 紧凑广告文本
        """
        skills = self._get_all_skills()[:max_skills]
        if not skills:
            return ""

        items = [f"{s.name}: {s.description[:80]}" for s in skills]
        total = len(self._get_all_skills())
        if total > max_skills:
            items.append(f"...及其他 {total - max_skills} 个技能")

        return f"## 可用技能\n" + "\n".join(f"- {item}" for item in items)

    # ----------------------------------------------------------------
    # Phase 2: Load
    # ----------------------------------------------------------------

    async def load_skill(
        self,
        skill_name: str,
    ) -> dict[str, Any]:
        """
        Phase 2: 加载技能

        1. 查找技能
        2. 返回完整指令
        3. 从 MCP 服务获取工具定义
        4. 缓存加载状态

        Args:
            skill_name: 技能名称

        Returns:
            dict: {
                "instructions": str,       # SKILL.md 正文
                "name": str,
                "description": str,
                "mcp_tools": list[dict],   # MCP 工具定义
                "has_references": bool,
                "has_scripts": bool,
                "max_rounds": int,
            }
        """
        skills = self._get_all_skills()
        skill = next((s for s in skills if s.name == skill_name), None)

        if skill is None:
            available = [s.name for s in skills]
            return {
                "instructions": f"错误: 未找到技能 '{skill_name}'。可用技能: {available}",
                "name": skill_name,
                "description": "",
                "mcp_tools": [],
                "has_references": False,
                "has_scripts": False,
                "max_rounds": 30,
                "error": f"未找到技能 '{skill_name}'",
            }

        # 获取 MCP 工具
        mcp_tools = await self._fetch_mcp_tools(skill)

        # 标记已加载
        self._loaded_skills[skill_name] = skill

        logger.info("技能加载完成: %s (MCP 工具: %d)", skill_name, len(mcp_tools))

        return {
            "instructions": skill.instructions,
            "name": skill.name,
            "description": skill.description,
            "mcp_tools": mcp_tools,
            "has_references": skill.has_references,
            "has_scripts": skill.has_scripts,
            "max_rounds": skill.max_rounds,
        }

    async def _fetch_mcp_tools(self, skill: Skill) -> list[dict[str, Any]]:
        """
        获取技能所需的 MCP 工具

        合并 tools 字段和 mcp_servers 字段指定的工具。

        Args:
            skill: 技能对象

        Returns:
            list[dict]: 去重后的工具定义列表
        """
        if not self.mcp_service:
            return []

        server_names: list[str] = []
        server_names.extend(skill.mcp_servers)

        all_tools: list[dict[str, Any]] = []
        if server_names:
            try:
                tools = await self.mcp_service.get_tools(server_names)
                all_tools.extend(tools)
            except Exception as e:
                logger.warning("获取 MCP 工具失败 (%s): %s", server_names, e)

        # 根据 tools 字段过滤
        skill_tool_names = set(skill.tools)
        if skill_tool_names:
            try:
                all_available = await self.mcp_service.get_all_tools()
                for tool in all_available:
                    name = tool.get("function", {}).get("name", "")
                    if name in skill_tool_names:
                        all_tools.append(tool)
            except Exception as e:
                logger.warning("获取全部 MCP 工具失败: %s", e)

        # 去重（按 name）
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for tool in all_tools:
            name = tool.get("function", {}).get("name", "")
            if name and name not in seen:
                seen.add(name)
                deduped.append(tool)

        return deduped

    # ----------------------------------------------------------------
    # Phase 3: Read Resource
    # ----------------------------------------------------------------

    async def read_resource(
        self,
        skill_name: str,
        resource_path: str,
    ) -> str:
        """
        Phase 3: 读取技能资源文件

        从已加载技能的 references/ 目录读取资源文件。
        包含路径逃逸安全检查。

        Args:
            skill_name: 技能名称
            resource_path: 资源文件相对路径

        Returns:
            str: 文件内容

        Raises:
            ValueError: 技能未加载、路径逃逸时抛出
            FileNotFoundError: 资源文件不存在时抛出
        """
        skill = self._loaded_skills.get(skill_name)
        if skill is None:
            # 尝试从磁盘加载
            skills = self._get_all_skills()
            skill = next((s for s in skills if s.name == skill_name), None)
            if skill is None:
                return f"错误: 技能 '{skill_name}' 未找到，请先调用 load_skill"

        ref_dir = skill.directory / "references"
        if not ref_dir.is_dir():
            return f"错误: 技能 '{skill_name}' 没有 references/ 目录"

        # 路径安全检查：禁止逃逸
        try:
            full_path = self._validate_resource_path(ref_dir, resource_path)
        except (ValueError, FileNotFoundError) as e:
            return f"错误: {e}"

        try:
            content = full_path.read_text(encoding="utf-8")
            logger.debug("读取资源: %s", full_path)
            return content
        except Exception as e:
            return f"错误: 读取资源失败: {e}"

    @staticmethod
    def _validate_resource_path(ref_dir: Path, resource_path: str) -> Path:
        """
        验证资源路径安全（防止目录逃逸）

        Args:
            ref_dir: references/ 目录路径
            resource_path: 请求的资源相对路径

        Returns:
            Path: 验证通过后的完整路径

        Raises:
            ValueError: 路径逃逸时抛出
            FileNotFoundError: 文件不存在时抛出
        """
        # 阻止绝对路径
        if resource_path.startswith("/") or ".." in resource_path.split("/"):
            raise ValueError(f"路径逃逸检测: {resource_path}")

        full_path = (ref_dir / resource_path).resolve()
        ref_dir_resolved = ref_dir.resolve()

        # 必须位于 references/ 目录内
        if not str(full_path).startswith(str(ref_dir_resolved)):
            raise ValueError(f"路径逃逸: {resource_path} → {full_path}")

        if not full_path.exists():
            raise FileNotFoundError(f"资源文件不存在: {resource_path}")

        if not full_path.is_file():
            raise ValueError(f"路径不是文件: {resource_path}")

        return full_path

    # ----------------------------------------------------------------
    # Phase 4: Execute Script
    # ----------------------------------------------------------------

    async def run_script(
        self,
        skill_name: str,
        script_name: str,
        script_args: str = "",
    ) -> str:
        """
        Phase 4: 执行技能脚本

        运行 skills/<skill_name>/scripts/ 下的脚本（30s 超时）。

        Args:
            skill_name: 技能名称
            script_name: 脚本文件名
            script_args: 脚本参数（空格分隔）

        Returns:
            str: 脚本执行输出或错误信息
        """
        skill = self._loaded_skills.get(skill_name)
        if skill is None:
            skills = self._get_all_skills()
            skill = next((s for s in skills if s.name == skill_name), None)
            if skill is None:
                return f"错误: 技能 '{skill_name}' 未找到"

        scripts_dir = skill.directory / "scripts"
        if not scripts_dir.is_dir():
            return f"错误: 技能 '{skill_name}' 没有 scripts/ 目录"

        script_path = scripts_dir / script_name
        if not script_path.exists() or not script_path.is_file():
            return f"错误: 脚本不存在: {script_name}"

        # 路径安全：必须在 scripts/ 目录内
        try:
            script_path = script_path.resolve()
            if not str(script_path).startswith(str(scripts_dir.resolve())):
                return f"错误: 路径逃逸: {script_name}"
        except (ValueError, OSError):
            return f"错误: 路径解析失败: {script_name}"

        # 执行（30s 超时）
        try:
            args_list = shlex.split(script_args) if script_args else []
            logger.debug("执行脚本: %s %s", script_path, args_list)

            loop = asyncio.get_event_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        [sys_executable(), str(script_path), *args_list],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        cwd=str(skill.directory),
                    ),
                ),
                timeout=35,  # 略高于 subprocess timeout
            )

            output = result.stdout or ""
            if result.stderr:
                output += f"\n[stderr]\n{result.stderr}"

            return output.strip() or "(无输出)"

        except asyncio.TimeoutError:
            logger.warning("脚本执行超时: %s", script_name)
            return f"错误: 脚本执行超时（30s）: {script_name}"
        except subprocess.TimeoutExpired:
            return f"错误: 脚本执行超时（30s）: {script_name}"
        except Exception as e:
            logger.exception("脚本执行异常: %s", script_name)
            return f"错误: 脚本执行失败: {e}"

    # ----------------------------------------------------------------
    # 内部
    # ----------------------------------------------------------------

    def _get_all_skills(self) -> list[Skill]:
        """
        获取所有技能（带缓存）

        Returns:
            list[Skill]: 技能列表
        """
        if self._all_skills is None:
            self._all_skills = self.loader.scan_skills(self.skills_dir)
        return self._all_skills

    def get_loaded_skills(self) -> dict[str, Skill]:
        """获取已加载的技能字典"""
        return dict(self._loaded_skills)

    def is_loaded(self, skill_name: str) -> bool:
        """检查技能是否已加载"""
        return skill_name in self._loaded_skills

    def reset(self) -> None:
        """重置加载状态（清空缓存和加载记录）"""
        self._all_skills = None
        self._loaded_skills.clear()
        logger.debug("技能服务状态已重置")


def sys_executable() -> str:
    """获取当前 Python 解释器路径"""
    import sys
    return sys.executable
