"""
反思引擎
=======
在任务完成后（FinalState），自动触发反思过程。

流程：
1. 检测 FinalState → 触发反思
2. 调用 LLM 做结构化反思
3. 从反思结果中提取经验教训
4. 如果 LLM 建议创建 Skill，调用 SkillBootstrapper
5. 将关键教训写入 MEMORY.md

反思是元认知的核心环节——没有反思就没有学习。
"""

import json
import logging
import re
from typing import Any

from agent.types import ReflectingState

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 反思提示词
# ----------------------------------------------------------------

REFLECTION_PROMPT = """
## 结构化反思

任务已完成。请从以下维度反思整个过程：

### 1. 任务复盘
- 任务目标是什么？
- 最终结果是否符合预期？
- 如果未完全成功，差距在哪里？

### 2. 过程分析
- 执行过程中遇到了哪些关键难点？
- 是如何解决的？
- 有没有走弯路或重复劳动？

### 3. 模式提取
- 本次任务中哪些步骤是可重复的通用模式？
- 能否抽象为一个可复用的方法？
- 这个模式适合什么场景？

### 4. Skill 提取
- 本次经验是否能形成一个可复用的 Skill？
- 如是，请给出 Skill 名称、描述和核心指令
- 这个 Skill 需要依赖哪些工具？

### 5. 改进点
- 下次做类似任务时，有什么可以改进的？
- 有哪些知识应该沉淀到长期记忆中？

### 输出格式
请以 **JSON 格式**输出反思结果：
```json
{{
    "summary": "整体复盘总结（一句话）",
    "success": true,
    "challenges": ["难点1", "难点2"],
    "solutions": ["解法1", "解法2"],
    "patterns": ["可复用的通用模式描述"],
    "improvements": ["改进点1", "改进点2"],
    "skill_suggestion": null,
    "memory_items": [{"name": "记忆名", "content": "记忆内容"}]
}}
```

如果建议创建 Skill，skill_suggestion 为：
```json
{{
    "skill_suggestion": {{
        "name": "skill-name",
        "description": "简短描述",
        "instructions": "Skill 指令文本",
        "tools": ["依赖的工具名"]
    }}
}}
```
"""


# ----------------------------------------------------------------
# ReflectionEngine
# ----------------------------------------------------------------

class ReflectionEngine:
    """
    反思引擎：任务完成后总结经验、提取可复用模式。

    引擎本身不持有 LLM——由外部传入 LLM 实例以支持测试。
    如果不提供 LLM，则使用 prompt-only 模式（仅返回提示文本）。
    """

    def __init__(self, llm: Any = None, memory_provider: Any = None):
        """
        初始化反思引擎

        Args:
            llm: 可选的 LLM 实例（用于实际 LLM 驱动的反思）
            memory_provider: 可选的 FileMemoryProvider 实例
        """
        self.llm = llm
        self.memory_provider = memory_provider

    # ----------------------------------------------------------------
    # 反思
    # ----------------------------------------------------------------

    async def reflect(
        self,
        task: str,
        messages: list[dict],
        final_result: str,
        tools_summary: str = "",
    ) -> ReflectingState:
        """
        执行反思并返回反思状态

        如果配置了 LLM，调用 LLM 做结构化反思；
        否则返回 prompt-only 状态。

        Args:
            task: 原始任务描述
            messages: 完整的消息历史
            final_result: 最终结果文本
            tools_summary: 工具使用摘要

        Returns:
            ReflectingState: 反思结果状态
        """
        prompt = self._build_reflection_prompt(
            task=task,
            final_result=final_result,
            tools_summary=tools_summary,
        )

        if self.llm:
            try:
                response = await self.llm(
                    messages=[{"role": "user", "content": prompt}],
                )
                llm_output = response.content or ""
                result = self._parse_reflection(llm_output)

                reflection_text = result.get("summary", llm_output[:500])
                lessons = (
                    result.get("challenges", [])
                    + result.get("improvements", [])
                    + result.get("patterns", [])
                )
                # 去重
                lessons = list(dict.fromkeys([l for l in lessons if l]))

                # 尝试写入记忆
                memory_items = result.get("memory_items", [])
                if memory_items and self.memory_provider:
                    await self._save_memory_items(memory_items)

                state = ReflectingState(
                    reflection=reflection_text,
                    lessons=lessons,
                    skills_created=[],
                )

                # 处理 Skill 建议
                skill_suggestion = result.get("skill_suggestion")
                if skill_suggestion:
                    logger.info(
                        "反思建议创建 Skill: %s",
                        skill_suggestion.get("name", "unknown"),
                    )

                return state

            except Exception as e:
                logger.warning("LLM 反思调用失败: %s", e)
                return ReflectingState(
                    reflection=f"反思失败: {e}",
                    lessons=[],
                )

        # 无 LLM：返回 prompt-only 状态
        return ReflectingState(
            reflection=f"请手动进行反思:\n{prompt}",
            lessons=[],
        )

    def _build_reflection_prompt(
        self,
        task: str,
        final_result: str,
        tools_summary: str = "",
    ) -> str:
        """
        构建反思提示词

        Args:
            task: 任务描述
            final_result: 最终结果
            tools_summary: 工具使用摘要

        Returns:
            str: 完整的反思提示词
        """
        context = f"## 任务\n{task}\n\n## 最终结果\n{final_result}\n"
        if tools_summary:
            context += f"\n## 工具使用\n{tools_summary}\n"

        return context + "\n" + REFLECTION_PROMPT

    # ----------------------------------------------------------------
    # 反思解析
    # ----------------------------------------------------------------

    def _parse_reflection(self, llm_output: str) -> dict:
        """
        从 LLM 输出中解析结构化反思结果

        使用平衡括号匹配处理嵌套 JSON。

        Args:
            llm_output: LLM 回复文本

        Returns:
            dict: 解析后的反思数据
        """
        result: dict = {}

        # 尝试提取 JSON 代码块（使用平衡括号匹配）
        json_block = self._extract_json_block(llm_output)
        if json_block:
            try:
                data = json.loads(json_block)
                if isinstance(data, dict):
                    result = data
            except json.JSONDecodeError:
                pass

        # 兜底：裸 JSON
        if not result:
            try:
                data = json.loads(llm_output)
                if isinstance(data, dict):
                    result = data
            except json.JSONDecodeError:
                pass

        # 确保包含关键字段
        result.setdefault("summary", llm_output[:200])
        result.setdefault("success", True)
        result.setdefault("challenges", [])
        result.setdefault("solutions", [])
        result.setdefault("patterns", [])
        result.setdefault("improvements", [])
        result.setdefault("memory_items", [])

        return result

    @staticmethod
    def _extract_json_block(text: str) -> str | None:
        """
        从文本中提取 JSON 代码块（处理平衡括号）

        Args:
            text: 文本

        Returns:
            str | None: 提取的 JSON 字符串
        """
        # 定位代码块起始
        markers = ["```json", "```JSON", "```"]
        start = -1
        for marker in markers:
            idx = text.find(marker)
            if idx >= 0:
                start = idx + len(marker)
                break

        if start < 0:
            return None

        # 跳过开头的空白和换行
        content = text[start:].lstrip()

        # 找第一个 {
        brace_start = content.find("{")
        if brace_start < 0:
            return None

        # 平衡括号匹配
        depth = 0
        in_string = False
        escape = False
        for i in range(brace_start, len(content)):
            ch = content[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"' and not escape:
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return content[brace_start:i + 1]

        return None

    # ----------------------------------------------------------------
    # 记忆持久化
    # ----------------------------------------------------------------

    async def _save_memory_items(self, items: list[dict]) -> None:
        """
        将反思中的记忆项写入长期记忆

        Args:
            items: [{"name": str, "content": str}, ...]
        """
        if not self.memory_provider:
            return

        for item in items:
            name = item.get("name", "reflection")
            content = item.get("content", "")
            if name and content:
                try:
                    self.memory_provider.add(
                        target=name,
                        content=content,
                        description=f"反思总结: {name}",
                        entry_type="feedback",
                    )
                    logger.debug("反思记忆已写入: %s", name)
                except Exception as e:
                    logger.warning("反思记忆写入失败: %s", e)
