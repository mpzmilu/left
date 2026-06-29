"""
上下文压缩器
===========
管理 Agent 上下文窗口，防止超出 LLM 的 context length 限制。

核心机制：
1. 触发条件：预估 token > context_length × 0.75
2. 三步压缩策略：
   ① 划分保护区（前 N 条 + 后 M 条）
   ② 修剪中间工具输出（_summarize_tool_result）
   ③ 调用 LLM 生成结构化摘要（13 字段模板）
3. 防抖：最近 5 次平均节省率 < 10% 时跳过
4. 三级降级：逐级提升压缩力度
"""

import json
import logging
import re
from collections import deque
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ---- 默认 Token 估算 ----

def default_estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """
    默认 token 估算函数

    按字符数粗略估算：中英文混合约 2-3 字符 / token。
    取 len/2 作为上界估算（宁早勿晚触发压缩）。

    Args:
        messages: 消息列表

    Returns:
        int: 估算的 token 数
    """
    total = 0
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total += len(block.get("text", ""))
        # 估算 tool_calls 开销
        if "tool_calls" in msg:
            for tc in msg["tool_calls"]:
                total += len(str(tc.get("function", {})))
    return max(total // 2, 1)  # 至少 1 token


LLM_SUMMARY_PROMPT = """你是一个对话压缩专家。请分析以下 Agent 交互记录，生成一个结构化的 13 字段摘要。
保留所有关键信息：任务目标、已执行动作、发现、决策、错误、用户偏好、下一步计划等。

请用以下 JSON 格式回答（只返回 JSON，不要其他内容）：
{
  "conversation_purpose": "对话的总体目的",
  "user_intent": "用户的明确意图",
  "completed_actions": ["已完成的关键动作列表"],
  "pending_actions": ["待完成的关键动作列表"],
  "key_findings": ["发现的重要信息"],
  "decisions_made": ["做出的决策"],
  "errors_encountered": ["遇到的错误"],
  "current_state": "当前状态描述",
  "tools_used": ["使用的工具列表"],
  "user_preferences": ["发现的用户偏好"],
  "relevant_context": "相关上下文信息",
  "next_steps": "下一步计划",
  "summary": "整体摘要（3-5句话）"
}

交互记录：
"""


class ContextCompressor:
    """
    上下文压缩器

    在 LLM 调用前检查上下文长度，超出阈值时执行压缩。

    Usage:
        compressor = ContextCompressor(
            context_length=128000,
            token_estimator=my_estimate_func,
        )
        compressed = await compressor.check_and_compress(messages)
    """

    def __init__(
        self,
        llm: Any | None = None,
        context_length: int = 128000,
        trigger_ratio: float = 0.75,
        token_estimator: Callable[[list[dict]], int] | None = None,
        protect_first: int = 3,
        protect_last: int = 6,
        debounce_window: int = 5,
        min_saving_rate: float = 0.10,
        tool_result_max_chars: int = 200,
    ):
        """
        初始化上下文压缩器

        Args:
            llm: LLM 实例（用于第三步结构化摘要），可选
            context_length: 上下文窗口最大长度
            trigger_ratio: 触发压缩的阈值比例
            token_estimator: token 估算函数
            protect_first: 前部保护区消息数
            protect_last: 尾部保护区消息数
            debounce_window: 防抖窗口大小
            min_saving_rate: 最低节省率，低于此值跳过压缩
            tool_result_max_chars: 工具结果截断阈值
        """
        self.llm = llm
        self.context_length = context_length
        self.trigger_ratio = trigger_ratio
        self.token_estimator = token_estimator or default_estimate_tokens
        self.protect_first = protect_first
        self.protect_last = protect_last
        self.tool_result_max_chars = tool_result_max_chars

        # 防抖
        self._saving_rates: deque[float] = deque(maxlen=debounce_window)
        self._debounce_threshold = debounce_window
        self._min_saving_rate = min_saving_rate

        # 降级状态
        self._degradation_level = 0

        # 压缩时跳过标记（防止递归）
        self._compressing = False

    # ----------------------------------------------------------------
    # 公开 API
    # ----------------------------------------------------------------

    async def check_and_compress(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        检查上下文是否需要压缩，需要则执行压缩

        三步策略：
        1. 划分保护区 + 修剪中间工具结果
        2. 若仍超限，调用 LLM 生成结构化摘要
        3. 若仍不够，逐级降级

        Args:
            messages: 原始消息列表

        Returns:
            list[dict]: 压缩后的消息列表
        """
        # 防递归
        if self._compressing:
            return messages

        # 估算 token
        estimated = self.token_estimator(messages)
        limit = int(self.context_length * self.trigger_ratio)

        if estimated <= limit:
            return messages

        logger.info(
            "上下文压缩触发: 预估 %d tokens > %d (%.1f%%)",
            estimated,
            limit,
            estimated / limit * 100,
        )

        original_token_count = estimated

        # --- 第一步：保护区 + 工具结果修剪 ---
        compressed = self._level0_compress(messages)
        after_step1 = self.token_estimator(compressed)
        saving_rate = (estimated - after_step1) / estimated

        logger.debug("第一步压缩: %d → %d tokens (节省 %.1f%%)",
                     estimated, after_step1, saving_rate * 100)

        # 检查是否足够
        if after_step1 <= limit:
            self._record_saving_rate(saving_rate)
            return compressed

        # --- 第二步：LLM 结构化摘要 ---
        if self.llm and not self._compressing:
            try:
                compressed = await self._llm_summarize(compressed, limit)
                after_step2 = self.token_estimator(compressed)
                saving_rate = (estimated - after_step2) / estimated
                logger.debug("第二步压缩: 最终 %d tokens (节省 %.1f%%)",
                             after_step2, saving_rate * 100)
                self._record_saving_rate(saving_rate)
                return compressed
            except Exception as e:
                logger.warning("LLM 摘要失败，使用降级方案: %s", e)

        # --- 第三步：降级 ---
        compressed = self._degrade(compressed, limit)
        after_degrade = self.token_estimator(compressed)
        final_saving = (estimated - after_degrade) / estimated
        self._record_saving_rate(final_saving)

        logger.info("压缩完成: %d → %d tokens (节省 %.1f%%)",
                    estimated, after_degrade, final_saving * 100)
        return compressed

    def reset(self) -> None:
        """重置压缩器状态（防抖计数、降级等级）"""
        self._saving_rates.clear()
        self._degradation_level = 0
        logger.debug("压缩器状态已重置")

    # ----------------------------------------------------------------
    # 防抖
    # ----------------------------------------------------------------

    def _record_saving_rate(self, rate: float) -> None:
        """
        记录压缩节省率

        Args:
            rate: 节省率（0.0 ~ 1.0）
        """
        self._saving_rates.append(rate)

    def _should_debounce(self) -> bool:
        """
        检查是否应跳过压缩（防抖）

        最近 N 次平均节省率低于阈值时返回 True。

        Returns:
            bool: True 表示应跳过压缩
        """
        if len(self._saving_rates) < self._debounce_threshold:
            return False
        avg = sum(self._saving_rates) / len(self._saving_rates)
        return avg < self._min_saving_rate

    # ----------------------------------------------------------------
    # 第零步：防抖检查
    # ----------------------------------------------------------------

    def _check_debounce(self) -> bool:
        """
        防抖检查：最近平均节省率是否过低

        Returns:
            bool: True 表示应跳过本轮压缩
        """
        if self._should_debounce():
            logger.debug("防抖跳过: 最近 %d 次平均节省率 < %.0f%%",
                         self._debounce_threshold,
                         self._min_saving_rate * 100)
            return True
        return False

    # ----------------------------------------------------------------
    # 第一步：保护区 + 工具结果修剪（Level 0 压缩）
    # ----------------------------------------------------------------

    def _level0_compress(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        基础压缩：保护边界 + 修剪中间工具结果

        Args:
            messages: 原始消息列表

        Returns:
            list[dict]: 压缩后的消息列表
        """
        if len(messages) <= self.protect_first + self.protect_last:
            # 消息太少，不压缩
            return messages

        protect_first = self.protect_first
        protect_last = self.protect_last

        # 划分保护区
        head = messages[:protect_first]
        middle = messages[protect_first:-protect_last] if protect_last > 0 else messages[protect_first:]
        tail = messages[-protect_last:] if protect_last > 0 else []

        # 修剪中间的工具结果
        compressed_middle = self._summarize_tool_results(middle)

        return head + compressed_middle + tail

    def _summarize_tool_results(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        修剪中间区域的工具输出

        对 role=tool 的消息，若内容超出阈值则截断。

        Args:
            messages: 待修剪的消息片段

        Returns:
            list[dict]: 修剪后的消息片段
        """
        result: list[dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "tool":
                content = msg.get("content", "")
                if isinstance(content, str) and len(content) > self.tool_result_max_chars:
                    truncated = content[:self.tool_result_max_chars]
                    msg = dict(msg)
                    msg["content"] = truncated + f"\n...（工具结果已截断，原长 {len(content)} 字符）"
                    msg["_compressed"] = True
            elif msg.get("role") == "assistant" and msg.get("content"):
                # 可选：对 assistant 的长回复也做截断
                content = msg.get("content", "")
                if isinstance(content, str) and len(content) > self.tool_result_max_chars * 2:
                    msg = dict(msg)
                    msg["content"] = content[:self.tool_result_max_chars * 2] + "\n...（回复已截断）"
                    msg["_compressed"] = True
            result.append(msg)
        return result

    # ----------------------------------------------------------------
    # 第二步：LLM 结构化摘要
    # ----------------------------------------------------------------

    async def _llm_summarize(
        self,
        messages: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        """
        使用 LLM 生成结构化摘要

        将中间区域（非保护区）压缩为一条 system 消息。

        Args:
            messages: 待压缩的消息列表
            limit: token 上限

        Returns:
            list[dict]: 压缩后的消息列表
        """
        if len(messages) <= self.protect_first + self.protect_last:
            return messages

        head = messages[:self.protect_first]
        middle = messages[self.protect_first:-self.protect_last] if self.protect_last > 0 else messages[self.protect_first:]
        tail = messages[-self.protect_last:] if self.protect_last > 0 else []

        # 准备摘要输入
        conversation_text = self._format_for_summary(middle)
        if not conversation_text.strip():
            return head + tail

        # 调用 LLM
        self._compressing = True
        try:
            summary_json = await self._call_llm_for_summary(conversation_text)
            summary_entry = {
                "role": "system",
                "content": f"<compressed-summary>\n{summary_json}\n</compressed-summary>",
                "_compressed": True,
            }
            return head + [summary_entry] + tail
        finally:
            self._compressing = False

    def _format_for_summary(self, messages: list[dict[str, Any]]) -> str:
        """
        将消息格式化为 LLM 摘要的输入文本

        Args:
            messages: 待摘要的消息列表

        Returns:
            str: 格式化文本
        """
        lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                lines.append(f"[{role}] {content[:500]}")
            if "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    lines.append(f"[assistant→tool] {func.get('name', '')}({func.get('arguments', '')})")
        return "\n".join(lines)

    async def _call_llm_for_summary(self, text: str) -> str:
        """
        调用 LLM 生成 13 字段结构化摘要

        Args:
            text: 待摘要的对话文本

        Returns:
            str: JSON 格式的结构化摘要

        Raises:
            RuntimeError: LLM 未配置时抛出
        """
        if not self.llm:
            raise RuntimeError("LLM 未配置，无法生成摘要")

        messages = [
            {"role": "system", "content": LLM_SUMMARY_PROMPT},
            {"role": "user", "content": text},
        ]
        response = await self.llm(messages)
        content = (response.content or "").strip()

        # 提取 JSON
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            content = json_match.group(0)

        # 验证 JSON 合法性
        try:
            parsed = json.loads(content)
            # 确保包含关键字段
            required = [
                "conversation_purpose", "user_intent",
                "completed_actions", "pending_actions",
                "summary",
            ]
            missing = [f for f in required if f not in parsed]
            if missing:
                logger.warning("摘要缺少字段: %s", missing)
        except json.JSONDecodeError:
            logger.warning("LLM 返回非 JSON 摘要，按原样使用")
            content = json.dumps({
                "summary": content[:500],
                "conversation_purpose": "摘要解析异常",
                "user_intent": "未知",
                "completed_actions": [],
                "pending_actions": [],
                "key_findings": [],
                "decisions_made": [],
                "errors_encountered": [],
                "current_state": "未知",
                "tools_used": [],
                "user_preferences": [],
                "relevant_context": content[:200],
                "next_steps": "未知",
            }, ensure_ascii=False)

        return content

    # ----------------------------------------------------------------
    # 第三步：降级压缩（Level 1-3）
    # ----------------------------------------------------------------

    def _degrade(
        self,
        messages: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        """
        逐级降级压缩

        从当前降级等级开始尝试，直到满足 token 上限或达到最高等级。

        Args:
            messages: 消息列表
            limit: token 上限

        Returns:
            list[dict]: 压缩后的消息列表
        """
        current = messages[:]
        max_level = 3

        for level in range(self._degradation_level + 1, max_level + 1):
            logger.info("执行降级压缩 Level %d", level)

            if level == 1:
                # Level 1: 减少尾部保护条数到 3
                self.protect_last = max(3, self.protect_last - 3)
                current = self._level0_compress(current)

            elif level == 2:
                # Level 2: 删除最早的 10 条工具结果（非保护区）
                current = self._delete_old_tool_results(current)

            elif level == 3:
                # Level 3: 仅保留 system + 最近 3 轮对话
                current = self._keep_minimal_rounds(current)

            # 检查是否足够
            tokens = self.token_estimator(current)
            if tokens <= limit:
                self._degradation_level = level
                logger.debug("降级 Level %d 有效: %d tokens", level, tokens)
                return current

        # 即使最高级降级也不够，返回尽力结果
        self._degradation_level = max_level
        logger.warning("降级到 Level %d 仍不足 %d tokens（实际 %d）",
                       max_level, limit, self.token_estimator(current))
        return current

    def _delete_old_tool_results(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        删除最早的非保护区工具结果（最多 10 条）

        Args:
            messages: 消息列表

        Returns:
            list[dict]: 处理后的消息列表
        """
        if len(messages) <= self.protect_first + 1:
            return messages

        # 只处理中间区域
        head = messages[:self.protect_first]
        middle = messages[self.protect_first:-self.protect_last] if self.protect_last > 0 else messages[self.protect_first:]
        tail = messages[-self.protect_last:] if self.protect_last > 0 else []

        # 删除前 10 条工具结果
        deleted = 0
        remaining: list[dict[str, Any]] = []
        for msg in middle:
            if msg.get("role") == "tool" and deleted < 10:
                deleted += 1
                continue
            remaining.append(msg)

        logger.debug("删除 %d 条旧工具结果", deleted)
        return head + remaining + tail

    def _keep_minimal_rounds(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        保留最少内容：system 消息 + 最近 3 轮对话

        "一轮" = user + assistant (可能含 tool_calls) + tool 结果

        Args:
            messages: 消息列表

        Returns:
            list[dict]: 精简后的消息列表
        """
        # 收集 system 消息
        system_msgs = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        # 取最后 3 轮的估计（从后往前数，直到包含 user 和 assistant 配对）
        # 简化：取最后 9 条非 system 消息（3 轮 × 约 3 条/轮），但至少保留 2 条
        keep_count = max(2, min(len(non_system), 9))
        recent = non_system[-keep_count:]

        result = system_msgs + recent
        logger.debug("最小保留: %d system + %d 最近消息 = %d 条",
                     len(system_msgs), len(recent), len(result))
        return result

    # ----------------------------------------------------------------
    # Todo 注入接口（预留）
    # ----------------------------------------------------------------

    def inject_todo(self, messages: list[dict[str, Any]], todo_text: str) -> list[dict[str, Any]]:
        """
        注入 Todo 信息到压缩后的消息中

        目前为预留接口，后续对接 TodoStore 后实现自动注入。

        Args:
            messages: 消息列表
            todo_text: Todo 内容

        Returns:
            list[dict]: 注入后的消息列表
        """
        if not todo_text:
            return messages
        # 追加一条 system 消息携带 todo 信息
        messages = list(messages)
        messages.append({
            "role": "system",
            "content": f"<pending-todo>\n{todo_text}\n</pending-todo>",
        })
        return messages
