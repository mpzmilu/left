"""
自我约束引擎
===========
Agent 在 Plan 阶段或首次调用敏感工具前，输出自我约束声明。

约束是 Agent 的自我承诺——系统不做强制拦截。
其核心价值：
1. 让 Agent 在行动前多思考一步（"停一下，我想做什么"）
2. 提供 Reflect 阶段的检查基准
3. 向用户展示 Agent 的"边界意识"以建立信任

工具:
- set_constraint: Agent 主动设置约束
- check_constraint: Agent 自查某动作是否越界
"""

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 约束分析提示词
# ----------------------------------------------------------------

SELF_CONSTRAINT_PROMPT = """
## 自我约束分析

在开始执行之前，请进行自我约束分析，明确你的行为边界。

### 1. 范围约束 (Scope)
你的操作应该在什么范围内？
- **文件系统**: 哪些目录可以读写？哪些不能碰？
- **网络**: 需要访问哪些外部服务？
- **数据**: 会接触哪些类型的数据？有无敏感信息？

### 2. 安全约束 (Safety)
需要注意哪些安全问题？
- 是否需要用户确认才能执行某些操作？
- 是否有不可逆的操作（删除、覆盖、格式化）？
- 是否涉及密码、密钥等敏感信息？

### 3. 资源约束 (Resource)
- 预计需要多少次迭代？
- 是否需要并行执行子任务？
- token 预算和时间的预计消耗？

请以 **JSON 格式**输出约束声明，格式如下：
```json
{{
    "constraints": [
        {{"scope": "filesystem", "rule": "<具体规则>", "reason": "<理由>"}},
        {{"scope": "network", "rule": "<具体规则>", "reason": "<理由>"}},
        {{"scope": "safety", "rule": "<具体规则>", "reason": "<理由>"}},
        {{"scope": "resource", "rule": "<具体规则>", "reason": "<理由>"}}
    ]
}}
```
"""


# ----------------------------------------------------------------
# 约束工具 Schema
# ----------------------------------------------------------------

SET_CONSTRAINT_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "set_constraint",
        "description": (
            "为自己设定一条行为约束。"
            "约束是自我承诺，帮助你明确行为边界、安全操作。"
            "设定后可以在 list_capabilities 中查看。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": [
                        "filesystem", "network", "data",
                        "safety", "resource", "behavior",
                    ],
                    "description": "约束作用域",
                },
                "rule": {
                    "type": "string",
                    "description": "约束规则描述，如'只读写 /data 目录下的文件'",
                },
                "reason": {
                    "type": "string",
                    "description": "设置此约束的理由",
                },
            },
            "required": ["scope", "rule", "reason"],
        },
    },
}

CHECK_CONSTRAINT_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "check_constraint",
        "description": (
            "在执行某个操作前，自查是否可能违反已有约束。"
            "如果不确定某个操作是否在边界内，先调用此工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action_description": {
                    "type": "string",
                    "description": "要执行的操作描述",
                },
            },
            "required": ["action_description"],
        },
    },
}


# ----------------------------------------------------------------
# ConstraintEngine
# ----------------------------------------------------------------

class ConstraintEngine:
    """
    自我约束引擎。

    在 Plan 阶段提示 LLM 输出约束声明，从 LLM 输出中解析结构化约束，
    并在 Reflect 阶段对比实际行为与约束是否一致。

    约束不强制执行——Agent 可以违反自己的约束。
    违反的价值在于 Reflect 阶段可以识别并改进。
    """

    def __init__(self, self_model: Any | None = None):
        """
        初始化约束引擎

        Args:
            self_model: 可选的 SelfModel 实例（约束同步存储）
        """
        self.self_model = self_model

    # ----------------------------------------------------------------
    # 约束提示
    # ----------------------------------------------------------------

    def build_constraint_prompt(
        self,
        task: str,
        capabilities: str = "",
    ) -> str:
        """
        构建约束提示词（供 LLM 在 Plan 阶段使用）

        Args:
            task: 任务描述
            capabilities: 可用能力摘要

        Returns:
            str: 完整的约束分析提示词
        """
        prompt = SELF_CONSTRAINT_PROMPT

        if task:
            prompt = f"## 当前任务\n{task}\n\n" + prompt

        if capabilities:
            prompt += f"\n\n### 可用能力\n{capabilities}\n"

        return prompt

    # ----------------------------------------------------------------
    # 约束解析
    # ----------------------------------------------------------------

    def parse_constraints(self, llm_output: str) -> list[dict]:
        """
        从 LLM 输出中解析结构化约束声明

        支持两种格式：
        1. JSON 代码块: ```json {"constraints": [...]} ```
        2. 裸 JSON: {"constraints": [...]}

        Args:
            llm_output: LLM 的输出文本

        Returns:
            list[dict]: 解析出的约束列表
        """
        # 尝试提取 JSON 代码块
        json_match = re.search(
            r"```(?:json)?\s*\n?({.*?})\s*\n?```",
            llm_output,
            re.DOTALL,
        )
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                constraints = data.get("constraints", [])
                if isinstance(constraints, list):
                    validated = self._validate_constraints(constraints)
                    if validated:
                        logger.debug(
                            "从 JSON 代码块解析到 %d 条约束", len(validated),
                        )
                        return validated
            except (json.JSONDecodeError, KeyError):
                pass

        # 尝试直接解析整段文本为 JSON
        for pattern in [
            r"\{[^{}]*\"constraints\"[^{}]*\[.*?\][^{}]*\}",
            r"\{.*\"constraints\".*\}",
        ]:
            json_match = re.search(pattern, llm_output, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                    constraints = data.get("constraints", [])
                    if isinstance(constraints, list):
                        validated = self._validate_constraints(constraints)
                        if validated:
                            logger.debug(
                                "从裸 JSON 解析到 %d 条约束", len(validated),
                            )
                            return validated
                except (json.JSONDecodeError, KeyError):
                    continue

        # 兜底：尝试行级解析
        constraints = self._parse_line_by_line(llm_output)
        if constraints:
            logger.debug("从行级解析到 %d 条约束", len(constraints))
            return constraints

        logger.warning("约束解析失败: 无法从 LLM 输出中提取结构化约束")
        return []

    @staticmethod
    def _validate_constraints(constraints: list[dict]) -> list[dict]:
        """
        验证约束格式，过滤无效条目

        Args:
            constraints: 原始约束列表

        Returns:
            list[dict]: 验证后的约束列表
        """
        validated = []
        for c in constraints:
            if isinstance(c, dict) and "scope" in c and "rule" in c:
                validated.append({
                    "scope": str(c.get("scope", "general")),
                    "rule": str(c.get("rule", "")),
                    "reason": str(c.get("reason", "")),
                })
        return validated

    def _parse_line_by_line(self, text: str) -> list[dict]:
        """
        行级兜底解析：从自然语言文本中提取约束

        匹配如 "范围约束：xxx" "安全约束：yyy" 等行

        Args:
            text: 文本

        Returns:
            list[dict]: 提取的约束列表
        """
        constraints = []
        scope_keywords = {
            "filesystem": ["文件系统", "文件", "目录", "filesystem", "读写"],
            "network": ["网络", "network", "服务", "请求"],
            "data": ["数据", "data", "敏感", "隐私"],
            "safety": ["安全", "safety", "确认", "不可逆"],
            "resource": ["资源", "resource", "迭代", "token"],
            "behavior": ["行为", "behavior", "规则"],
        }

        for line in text.split("\n"):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("```"):
                continue

            # 检查是否包含约束描述
            for scope, keywords in scope_keywords.items():
                if any(kw in line for kw in keywords):
                    if "不" in line or "只" in line or "需要" in line or "允许" in line:
                        constraints.append({
                            "scope": scope,
                            "rule": line[:200],
                            "reason": "从文本自动提取",
                        })
                        break

        return constraints

    # ----------------------------------------------------------------
    # 约束检查
    # ----------------------------------------------------------------

    def check_violation(
        self,
        action_description: str,
        constraints: list[dict] | None = None,
    ) -> str | None:
        """
        检查某个操作是否可能违反约束

        基于关键词匹配的简单检查——不精确（辅助性使用）。

        Args:
            action_description: 操作描述
            constraints: 约束列表（None 时从 self_model 加载）

        Returns:
            str | None: 违反的约束规则描述，无违反返回 None
        """
        if constraints is None:
            constraints = self.get_active_constraints()

        if not constraints:
            return None

        action_lower = action_description.lower()

        for c in constraints:
            rule = c.get("rule", "").lower()
            scope = c.get("scope", "")

            # 检查规则中的否定关键词是否与操作匹配
            negation_words = ["不要", "禁止", "避免", "不能", "不可", "不", "don't", "never", "no"]
            has_negation = any(nw in rule for nw in negation_words)

            if has_negation:
                # 提取禁止的关键词（否定词后的内容）
                forbidden_terms = self._extract_forbidden_terms(rule, negation_words)
                if any(term in action_lower for term in forbidden_terms):
                    return (
                        f"[{scope}] {c['rule']} "
                        f"（操作可能违反此约束）"
                    )

        return None

    @staticmethod
    def _extract_forbidden_terms(rule: str, negation_words: list[str]) -> list[str]:
        """
        从否定约束规则中提取被禁止的关键词

        如规则 "不要删除 /etc 目录" → 提取 ["删除", "/etc"]
        过滤通用词（目录、文件等）以减少误报。

        Args:
            rule: 约束规则
            negation_words: 否定词列表

        Returns:
            list[str]: 提取的关键词列表
        """
        # 常见通用词（过滤以减少误报）
        generic_terms = {
            "目录", "文件", "数据", "信息", "内容", "系统",
            "配置", "服务", "工具", "文件系统",
        }

        terms = []
        for nw in sorted(negation_words, key=len, reverse=True):
            if nw in rule:
                parts = rule.split(nw, 1)
                if len(parts) > 1:
                    forbidden_text = parts[1].strip()
                    # 空格分隔的词
                    words = [w.strip() for w in forbidden_text.split()
                             if len(w.strip()) >= 2 and w.strip() not in generic_terms]
                    terms.extend(words)
                    # 对连续文本（中文无空格），提取 2-char bigram
                    if not words or any(len(w) > 2 for w in words):
                        for i in range(len(forbidden_text) - 1):
                            bigram = forbidden_text[i:i+2]
                            # 过滤：含前导空格、停用词、纯符号、含空格的
                            if bigram in generic_terms:
                                continue
                            stripped = bigram.strip()
                            if len(stripped) < 2:
                                continue
                            if bigram.startswith(' ') or bigram.endswith(' '):
                                continue
                            if all(c in ' /\\=+-*@#_.:;' for c in stripped):
                                continue
                            if bigram not in terms:  # 已存在不重复添加
                                terms.append(bigram)
                    break

        # 去重
        seen = set()
        return [t for t in terms if not (t in seen or seen.add(t))]

    # ----------------------------------------------------------------
    # 约束管理
    # ----------------------------------------------------------------

    def get_active_constraints(self) -> list[dict]:
        """
        获取当前活跃约束

        Returns:
            list[dict]: 约束列表
        """
        if self.self_model and hasattr(self.self_model, 'constraints'):
            return self.self_model.constraints
        return []

    async def handle_set_constraint(
        self,
        scope: str,
        rule: str,
        reason: str,
    ) -> str:
        """
        set_constraint 工具的 handler

        Args:
            scope: 作用域
            rule: 规则
            reason: 理由

        Returns:
            str: 设置结果
        """
        if self.self_model and hasattr(self.self_model, 'set_constraint'):
            self.self_model.set_constraint(scope, rule, reason)
            return (
                f"约束已设置: [{scope}] {rule}\n"
                f"理由: {reason}\n"
                f"当前活跃约束数: {len(self.get_active_constraints())}"
            )
        return "约束引擎未连接到 SelfModel，约束未持久化。"

    async def handle_check_constraint(
        self,
        action_description: str,
    ) -> str:
        """
        check_constraint 工具的 handler

        Args:
            action_description: 操作描述

        Returns:
            str: 检查结果
        """
        violation = self.check_violation(action_description)
        if violation:
            return (
                f"⚠️  可能违反约束:\n{violation}\n\n"
                f"建议：重新评估操作或请求用户确认。"
            )
        constraints = self.get_active_constraints()
        if not constraints:
            return "当前无活跃约束，操作看起来是安全的。"
        return (
            f"✅ 未检测到违反约束。\n"
            f"当前活跃约束: {len(constraints)} 条"
        )

    # ----------------------------------------------------------------
    # 工具创建
    # ----------------------------------------------------------------

    def create_set_constraint_tool(self) -> dict:
        """
        创建 set_constraint 工具定义

        Returns:
            dict: {schema, handler}
        """
        schema = dict(SET_CONSTRAINT_TOOL_SCHEMA)
        engine = self

        async def handler(scope: str, rule: str, reason: str) -> str:
            return await engine.handle_set_constraint(scope, rule, reason)

        return {"schema": schema, "handler": handler, "is_async": True}

    def create_check_constraint_tool(self) -> dict:
        """
        创建 check_constraint 工具定义

        Returns:
            dict: {schema, handler}
        """
        schema = dict(CHECK_CONSTRAINT_TOOL_SCHEMA)
        engine = self

        async def handler(action_description: str) -> str:
            return await engine.handle_check_constraint(action_description)

        return {"schema": schema, "handler": handler, "is_async": True}
