"""
自我认知模型
===========
维护 Agent 对自身能力的认知，包括已注册的工具、已加载的 Skill、
当前运行时配置和活跃约束集。

通过 list_capabilities 工具向 Agent 暴露自身能力清单，
使 Agent 能够感知能力边界，诊断能力缺口。
"""

import logging
from typing import Any

from tools.registry import ToolRegistry, ToolEntry

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# Skill 摘要类型（避免与 skill_loader 的强耦合）
# ----------------------------------------------------------------

class SkillSummary:
    """轻量技能摘要（避免循环导入）"""
    def __init__(self, name: str = "", description: str = "", summary: str = ""):
        self.name = name
        self.description = description
        self.summary = summary


# ----------------------------------------------------------------
# Self-Model 工具 Schema
# ----------------------------------------------------------------

LIST_CAPABILITIES_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_capabilities",
        "description": "查看自身当前可用的所有能力和资源。"
                       "包括已注册的工具列表、已加载的 Skill 列表、"
                       "当前运行时配置和自我约束。"
                       "当不确定自己是否能完成某任务时，先调用此工具确认。",
        "parameters": {
            "type": "object",
            "properties": {
                "filter": {
                    "type": "string",
                    "enum": ["all", "tools", "skills", "constraints", "config"],
                    "description": "过滤类型：all=全部, tools=仅工具, "
                                   "skills=仅技能, constraints=仅约束, config=仅配置",
                },
            },
            "required": [],
        },
    },
}


# ----------------------------------------------------------------
# SelfModel
# ----------------------------------------------------------------

class SelfModel:
    """
    Agent 的自我认知模型。

    维护四个维度的自我认知：
    - tools: 已注册的工具清单
    - skills: 已加载的 Skill 清单
    - constraints: 当前活跃的自我约束
    - config: 运行时配置（LLM 型号、迭代限制等）

    不持有任何执行能力——只做信息汇聚和查询。
    tools/skills 的变更由外部（ToolRegistry、SkillLoader）驱动。
    """

    def __init__(
        self,
        registry: ToolRegistry | None = None,
    ):
        """
        初始化自我认知模型

        Args:
            registry: 可选的 ToolRegistry 实例
        """
        self._registry = registry
        self._tools_cache: list[ToolEntry] = []
        self._cache_gen: int = -1

        # Agent 运行时配置（由外部设置）
        self.config: dict[str, Any] = {}

        # 当前活跃的自我约束
        self.constraints: list[dict] = []
        """每条: {"scope": str, "rule": str, "reason": str, "set_at": str}"""

    # ----------------------------------------------------------------
    # 工具查询
    # ----------------------------------------------------------------

    def _refresh_tools(self) -> list[ToolEntry]:
        """刷新工具缓存（当 generation 变化时）"""
        if self._registry is None:
            return []
        gen = self._registry.generation
        if gen != self._cache_gen:
            self._tools_cache = self._registry.list_tools()
            self._cache_gen = gen
        return self._tools_cache

    def list_tools(self) -> list[dict]:
        """
        获取工具清单（含名称和描述）

        Returns:
            list[dict]: [{"name": str, "description": str}, ...]
        """
        return [
            {"name": t.name, "description": t.description, "toolset": t.toolset}
            for t in self._refresh_tools()
        ]

    def has_tool(self, name: str) -> bool:
        """
        检查是否拥有某工具

        Args:
            name: 工具名称

        Returns:
            bool: 是否存在
        """
        return any(t.name == name for t in self._refresh_tools())

    def has_tool_for_task(self, task_description: str) -> list[str]:
        """
        根据任务描述查找匹配的工具

        基于字符二元组（bigram）匹配，支持中英文混排。
        提取任务描述和工具描述/名的字符二元组集合，检查是否有交集。

        Args:
            task_description: 任务描述

        Returns:
            list[str]: 可能匹配的工具名列表
        """
        matches = []
        task_lower = task_description.lower()

        # 提取任务描述中的所有字符二元组
        task_bigrams: set[str] = set()
        for i in range(len(task_lower) - 1):
            bg = task_lower[i:i+2]
            if bg.strip():
                task_bigrams.add(bg)

        if not task_bigrams:
            return []

        for t in self._refresh_tools():
            combined = (t.name.lower() + " " + t.description.lower())
            # 提取工具名+描述的字符二元组
            tool_bigrams: set[str] = set()
            for i in range(len(combined) - 1):
                bg = combined[i:i+2]
                if bg.strip():
                    tool_bigrams.add(bg)

            # 检查交集
            if task_bigrams & tool_bigrams:
                matches.append(t.name)

        return matches

    # ----------------------------------------------------------------
    # Skill 查询
    # ----------------------------------------------------------------

    def list_skills(self) -> list[dict]:
        """
        获取 Skill 清单

        由外部通过 update_skills() 设置。

        Returns:
            list[dict]: [{"name": str, "description": str}, ...]
        """
        return getattr(self, "_skills_cache", [])

    def has_skill(self, name: str) -> bool:
        """检查是否拥有某 Skill"""
        return any(s.get("name") == name for s in self.list_skills())

    def update_skills(self, skills: list[dict]) -> None:
        """
        更新 Skill 清单（由外部调用）

        Args:
            skills: [{"name": str, "description": str, "summary": str}, ...]
        """
        self._skills_cache = list(skills)

    # ----------------------------------------------------------------
    # 约束管理
    # ----------------------------------------------------------------

    def set_constraint(self, scope: str, rule: str, reason: str) -> dict:
        """
        设置一条自我约束

        Args:
            scope: 约束作用域（filesystem/network/data/behavior 等）
            rule: 约束规则描述
            reason: 设置此约束的理由

        Returns:
            dict: 添加的约束条目
        """
        entry = {
            "scope": scope,
            "rule": rule,
            "reason": reason,
        }
        self.constraints.append(entry)
        logger.debug("自我约束已添加: [%s] %s", scope, rule)
        return entry

    def clear_constraints(self) -> None:
        """清除所有约束"""
        self.constraints.clear()
        logger.debug("所有自我约束已清除")

    # ----------------------------------------------------------------
    # 能力摘要
    # ----------------------------------------------------------------

    def get_capability_summary(self) -> str:
        """
        返回能力摘要文本（供 LLM 感知自身能力）

        格式化为一个结构化的 Markdown 文本块，
        包含工具、Skill、约束和配置信息。

        Returns:
            str: 能力摘要 Markdown 文本
        """
        lines = ["## 自我能力摘要\n"]

        # 工具清单
        tools = self.list_tools()
        if tools:
            lines.append("### 可用工具")
            for t in tools:
                lines.append(f"- **{t['name']}**: {t['description']}")
            lines.append("")
        else:
            lines.append("### 可用工具\n（无）\n")

        # Skill 清单
        skills = self.list_skills()
        if skills:
            lines.append("### 已加载 Skill")
            for s in skills:
                desc = s.get("description", s.get("summary", ""))
                lines.append(f"- **{s['name']}**: {desc}")
            lines.append("")
        else:
            lines.append("### 已加载 Skill\n（无）\n")

        # 约束
        if self.constraints:
            lines.append("### 自我约束")
            for c in self.constraints:
                lines.append(f"- [{c['scope']}] {c['rule']} （理由: {c['reason']}）")
            lines.append("")

        # 配置
        if self.config:
            lines.append("### 运行配置")
            for k, v in self.config.items():
                lines.append(f"- {k}: {v}")
            lines.append("")

        return "\n".join(lines)

    # ----------------------------------------------------------------
    # list_capabilities 工具 handler
    # ----------------------------------------------------------------

    async def handle_list_capabilities(self, filter: str = "all") -> str:
        """
        list_capabilities 工具的 handler

        Args:
            filter: 过滤类型

        Returns:
            str: 能力清单文本
        """
        if filter == "tools":
            tools = self.list_tools()
            if not tools:
                return "当前无可用工具。"
            lines = ["## 可用工具\n"]
            for t in tools:
                lines.append(f"- **{t['name']}**: {t['description']}")
            return "\n".join(lines)

        if filter == "skills":
            skills = self.list_skills()
            if not skills:
                return "当前无已加载的 Skill。"
            lines = ["## 已加载 Skill\n"]
            for s in skills:
                lines.append(f"- **{s['name']}**: {s.get('description', '')}")
            return "\n".join(lines)

        if filter == "constraints":
            if not self.constraints:
                return "当前无活跃的自我约束。"
            lines = ["## 当前自我约束\n"]
            for c in self.constraints:
                lines.append(f"- [{c['scope']}] {c['rule']}")
            return "\n".join(lines)

        if filter == "config":
            if not self.config:
                return "当前无配置信息。"
            lines = ["## 运行配置\n"]
            for k, v in self.config.items():
                lines.append(f"- {k}: {v}")
            return "\n".join(lines)

        # filter == "all"
        return self.get_capability_summary()
