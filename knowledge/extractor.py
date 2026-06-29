"""
知识提取器
=========
从 Agent 与用户的交互中提取可复用的结构化知识。

输入：交互记录（need + user_input + conversation + result）
输出：KnowledgeEntry（name + summary + content + metadata）

提取策略：
1. 如果用户提供了 API 文档 → 提取端点、方法、参数 → 生成工具定义
2. 如果用户提供了自然语言指令 → 提取步骤 → 生成 SKILL.md
3. 如果是对话中沉淀的经验 → 提取模式 → 生成参考文档
"""

import json
import logging
import re
import uuid
from typing import Any

from knowledge.schemas import (
    KnowledgeEntry,
    KNOWLEDGE_TYPES,
)

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# SKILL.md 模板
# ----------------------------------------------------------------

SKILL_MD_TEMPLATE = """---
name: {name}
description: {description}
metadata:
  version: 1.0.0
  author: agent-learned
  source: {source}
  learned_at: {learned_at}
tools: {tools}
max_rounds: 30
---

## 指令

{instructions}

## 来源

此 Skill 由 Agent 在与用户的交互中自动学习生成。
"""

TOOL_DEFINITION_TEMPLATE = """{{
    "description": "{description}",
    "schema": {schema},
    "handler_code": "{handler_code}"
}}
"""


# ----------------------------------------------------------------
# SkillExtractor
# ----------------------------------------------------------------

class SkillExtractor:
    """
    知识提取器

    从交互记录中提取可复用的知识，生成标准化 KnowledgeEntry。
    """

    async def extract(self, interaction: dict) -> KnowledgeEntry | None:
        """
        从交互中提取知识条目

        Args:
            interaction: 交互记录
                {
                    "need": str,           # 需求描述
                    "source": str,         # user_provided / api_doc / conversation
                    "user_input": str,     # 用户提供的内容
                    "conversation": list,  # 对话历史（可选）
                    "result": str,         # 最终结果
                    "type": str,           # skill / tool / api_document
                    "name": str,           # 推荐名称（可选）
                }

        Returns:
            KnowledgeEntry | None: 提取结果
        """
        need = interaction.get("need", "")
        source = interaction.get("source", "user_provided")
        user_input = interaction.get("user_input", "")
        result = interaction.get("result", "")
        entry_type = self._determine_type(interaction)
        name = interaction.get("name", "") or self._generate_name(need, entry_type)

        if not need or not user_input:
            logger.warning("交互记录不完整: 缺少 need 或 user_input")
            return None

        # 根据类型执行不同的提取策略
        if entry_type == "skill_definition":
            return await self._extract_skill(name, need, user_input, source)
        elif entry_type == "tool_definition":
            return await self._extract_tool(name, need, user_input, source)
        elif entry_type == "api_document":
            return self._extract_document(name, need, user_input, source)
        else:
            logger.warning("未知知识类型: %s", entry_type)
            return None

    # ----------------------------------------------------------------
    # 类型判定
    # ----------------------------------------------------------------

    def _determine_type(self, interaction: dict) -> str:
        """
        确定知识类型

        优先使用用户指定的 type（支持短名称如 skill/tool/api），
        否则根据内容自动判定。
        """
        specified = interaction.get("type", "")

        # 短名称映射
        short_map = {
            "tool": "tool_definition",
            "skill": "skill_definition",
            "api": "api_document",
            "document": "api_document",
            "api_doc": "api_document",
        }

        if specified in KNOWLEDGE_TYPES:
            return specified
        if specified in short_map:
            return short_map[specified]

        user_input = interaction.get("user_input", "").lower()

        # 根据关键词自动判定
        if any(kw in user_input for kw in ["api", "接口", "端点", "endpoint", "http"]):
            return "tool_definition"
        if any(kw in user_input for kw in ["步骤", "skill", "技能", "方法"]):
            return "skill_definition"
        if any(kw in user_input for kw in ["文档", "手册", "说明", "guide", "doc"]):
            return "api_document"

        # 默认：工具定义
        return "tool_definition"

    def _generate_name(self, need: str, entry_type: str) -> str:
        """
        从需求描述中生成名称

        Args:
            need: 需求文本
            entry_type: 知识类型

        Returns:
            str: kebab-case 名称
        """
        prefix = entry_type.split("_")[0]  # tool / skill / api

        # 提取关键词
        words = re.findall(r"[a-zA-Z一-鿿]+", need)
        keywords = [w for w in words if len(w) >= 2][:3]
        if keywords:
            name = "-".join(keywords).lower()
            return f"{prefix}_{name}"

        return f"{prefix}_{uuid.uuid4().hex[:6]}"

    # ----------------------------------------------------------------
    # 提取：Skill
    # ----------------------------------------------------------------

    async def _extract_skill(
        self,
        name: str,
        need: str,
        user_input: str,
        source: str,
    ) -> KnowledgeEntry | None:
        """提取为 SKILL.md 格式"""
        # 从 user_input 中提取步骤
        steps = self._extract_steps(user_input)
        instructions = self._build_instructions(need, steps, user_input)

        # 识别依赖工具
        tools = self._detect_tools(user_input)

        content = SKILL_MD_TEMPLATE.format(
            name=name,
            description=self._generate_description(need, user_input),
            source=source,
            learned_at="",
            tools=str(tools),
            instructions=instructions,
        )

        summary = f"Skill: {name}. 用于 {need[:100]}"

        return KnowledgeEntry(
            id=f"skill_{name}",
            type="skill_definition",
            name=name,
            summary=summary,
            content=content,
            metadata={
                "source": source,
                "tools": tools,
                "need": need,
            },
        )

    # ----------------------------------------------------------------
    # 提取：Tool
    # ----------------------------------------------------------------

    async def _extract_tool(
        self,
        name: str,
        need: str,
        user_input: str,
        source: str,
    ) -> KnowledgeEntry | None:
        """提取为工具定义"""
        schema = self._extract_schema(user_input)
        description = self._generate_description(need, user_input)

        # 不再生成可执行代码 -> 改用安全的结构化元数据
        # handler_type 指示桥接器使用何种安全处理器
        content = json.dumps({
            "handler_type": "placeholder",
            "description": description,
            "schema": schema,
            "user_input": user_input[:500],
            "need": need,
        }, ensure_ascii=False, indent=2)

        return KnowledgeEntry(
            id=f"tool_{name}",
            type="tool_definition",
            name=name,
            summary=f"Tool: {name}. {description[:100]}",
            content=content,
            metadata={
                "source": source,
                "need": need,
            },
        )

    # ----------------------------------------------------------------
    # 提取：API 文档
    # ----------------------------------------------------------------

    def _extract_document(
        self,
        name: str,
        need: str,
        user_input: str,
        source: str,
    ) -> KnowledgeEntry:
        """提取为 API 文档"""
        summary = f"API 文档: {name}. 用于 {need[:100]}"

        return KnowledgeEntry(
            id=f"api_{name}",
            type="api_document",
            name=name,
            summary=summary,
            content=user_input,
            metadata={
                "source": source,
                "need": need,
            },
        )

    # ----------------------------------------------------------------
    # 辅助方法
    # ----------------------------------------------------------------

    def _extract_steps(self, text: str) -> list[str]:
        """从文本中提取步骤列表"""
        steps = []

        # 尝试匹配编号列表
        numbered = re.findall(r"(?:^|\n)\s*\d+[.、．]\s*(.+?)(?=\n|$)", text)
        if numbered:
            steps = [s.strip() for s in numbered if s.strip()]
            return steps

        # 尝试匹配 Markdown 列表
        bullets = re.findall(r"(?:^|\n)\s*[-*+]\s*(.+?)(?=\n|$)", text)
        if bullets:
            steps = [s.strip() for s in bullets if s.strip()]

        return steps

    def _build_instructions(
        self,
        need: str,
        steps: list[str],
        user_input: str,
    ) -> str:
        """构建指令正文"""
        parts = [f"## 概述\n{need}\n"]

        if steps:
            parts.append("## 步骤\n")
            for i, step in enumerate(steps, 1):
                parts.append(f"{i}. {step}")
            parts.append("")

        parts.append("## 参考\n")
        parts.append(f"来源信息:\n{user_input[:2000]}\n")

        return "\n".join(parts)

    def _generate_description(self, need: str, user_input: str) -> str:
        """生成描述"""
        # 取 need 前 100 字 + user_input 前 50 字
        desc = need.strip()[:100]
        if len(desc) < 20:
            desc = user_input.strip()[:100]
        return desc

    def _detect_tools(self, text: str) -> list[str]:
        """
        从文本中检测依赖的工具

        查找常见的工具名关键词。
        """
        tool_keywords = {
            "bash": ["bash", "shell", "命令", "命令行"],
            "http_request": ["http", "api", "请求", "get", "post", "curl"],
            "file_read": ["读取文件", "cat", "打开文件"],
            "file_write": ["写入文件", "创建文件", "保存"],
            "mysql_query": ["mysql", "数据库", "sql", "查询"],
        }

        text_lower = text.lower()
        detected = []
        for tool_name, keywords in tool_keywords.items():
            if any(kw in text_lower for kw in keywords):
                detected.append(tool_name)

        return detected or ["bash"]  # 默认至少需要 bash

    def _extract_schema(self, text: str) -> dict:
        """
        从用户提供的 API 描述中提取参数 Schema

        尝试识别 URL 参数、请求头等信息。
        """
        schema: dict = {
            "type": "object",
            "properties": {},
        }

        # 尝试查找 URL
        urls = re.findall(r"https?://[^\s,，。]+", text)
        if urls:
            schema["properties"]["url"] = {
                "type": "string",
                "description": f"API 端点: {urls[0]}",
            }
            schema["properties"]["method"] = {
                "type": "string",
                "enum": ["GET", "POST", "PUT", "DELETE"],
                "description": "HTTP 方法",
            }
            schema["properties"]["params"] = {
                "type": "object",
                "description": "请求参数",
            }
            schema["required"] = ["url"]

        # 如果没找到 URL，使用通用 schema
        if not schema["properties"]:
            schema = {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "输入参数",
                    },
                },
            }

        return schema
