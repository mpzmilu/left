"""
迭代控制器
=========
管理 Agent 的迭代预算和模式检测，防止无限循环和资源耗尽。

核心功能：
1. IterationBudget: 三重预算（迭代次数/token/时间）
2. 模式检测：识别重复工具调用和震荡
3. 进展评估：每 N 轮调用 LLM 自评完成度
"""

import logging
import time
from collections import deque
from typing import Any

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 默认限制
# ----------------------------------------------------------------

DEFAULT_MAX_ITERATIONS = 90
DEFAULT_MAX_TOKENS = 500_000
DEFAULT_MAX_TIME_SECONDS = 1800
PROGRESS_ASSESS_INTERVAL = 20
OSCILLATION_WINDOW = 6  # 检测窗口大小
OSCILLATION_THRESHOLD = 4  # 重复次数阈值


class IterationBudget:
    """
    迭代预算控制器

    三重预算（任一超限即停止）：
    - max_iterations: 最大迭代轮数
    - max_tokens: 最大 token 消耗
    - max_time: 最大运行时间（秒）

    Usage:
        budget = IterationBudget(max_iterations=90, max_tokens=500000)
        allowed, reason = budget.consume(tokens=150)
        if not allowed:
            print(f"停止: {reason}")
    """

    def __init__(
        self,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_time: float = DEFAULT_MAX_TIME_SECONDS,
    ):
        """
        初始化迭代预算

        Args:
            max_iterations: 最大迭代轮数
            max_tokens: 最大 token 消耗（估算值）
            max_time: 最大运行时间（秒）
        """
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.max_time = max_time

        # 运行时状态
        self.iteration_count = 0
        self.token_count = 0
        self.start_time: float | None = None
        self._exhausted_reason: str | None = None

        # 震荡检测（记录最近工具名）
        self._tool_history: deque[str] = deque(maxlen=OSCILLATION_WINDOW * 2)

        # 进展评估
        self._last_assessment_round = 0
        self._confidence: float = 1.0  # 完成度置信度

    # ----------------------------------------------------------------
    # 属性
    # ----------------------------------------------------------------

    @property
    def elapsed(self) -> float:
        """已运行秒数"""
        if self.start_time is None:
            return 0.0
        return time.monotonic() - self.start_time

    @property
    def is_exhausted(self) -> bool:
        """是否已耗尽"""
        return self._exhausted_reason is not None

    @property
    def remaining_iterations(self) -> int:
        """剩余可用迭代次数"""
        return max(0, self.max_iterations - self.iteration_count)

    @property
    def is_iteration_approaching_limit(self) -> bool:
        """是否接近迭代上限（剩余 < 20%）"""
        if self.max_iterations <= 0:
            return False
        return self.iteration_count >= self.max_iterations * 0.8

    # ----------------------------------------------------------------
    # 消耗
    # ----------------------------------------------------------------

    def consume(self, tokens: int = 0) -> tuple[bool, str]:
        """
        消耗一次迭代

        检查三重预算，未超限则消耗一次。

        Args:
            tokens: 本轮消耗的 token 数（估算）

        Returns:
            tuple[bool, str]: (是否允许继续, 停止原因)
        """
        if self._exhausted_reason:
            return False, self._exhausted_reason

        # 初始化计时器
        if self.start_time is None:
            self.start_time = time.monotonic()

        self.iteration_count += 1
        self.token_count += tokens

        # ----- 检查迭代次数 -----
        if self.max_iterations > 0 and self.iteration_count > self.max_iterations:
            self._exhausted_reason = (
                f"超过最大迭代次数 {self.max_iterations}"
            )
            logger.warning("迭代预算耗尽: %s", self._exhausted_reason)
            return False, self._exhausted_reason

        # ----- 检查 token 预算 -----
        if self.max_tokens > 0 and self.token_count > self.max_tokens:
            self._exhausted_reason = (
                f"超过最大 token 消耗 {self.max_tokens}"
            )
            logger.warning("Token 预算耗尽: %s", self._exhausted_reason)
            return False, self._exhausted_reason

        # ----- 检查时间预算 -----
        if self.max_time > 0 and self.elapsed > self.max_time:
            self._exhausted_reason = (
                f"超过最大运行时间 {self.max_time}s"
            )
            logger.warning("时间预算耗尽: %s", self._exhausted_reason)
            return False, self._exhausted_reason

        return True, ""

    # ----------------------------------------------------------------
    # 震荡检测
    # ----------------------------------------------------------------

    def record_tool_call(self, tool_name: str) -> None:
        """
        记录一次工具调用（用于震荡检测）

        Args:
            tool_name: 工具名称
        """
        self._tool_history.append(tool_name)

    def has_oscillation(self) -> bool:
        """
        检测工具调用是否陷入震荡（重复模式）

        检查最近 N 次工具调用中是否有工具出现次数超过阈值。

        Returns:
            bool: 检测到震荡返回 True
        """
        if len(self._tool_history) < OSCILLATION_WINDOW:
            return False

        # 统计最近窗口内的工具调用
        recent = list(self._tool_history)[-OSCILLATION_WINDOW:]
        from collections import Counter
        counts = Counter(recent)

        # 如果有任何工具出现 >= threshold 次，视为震荡
        most_common = counts.most_common(1)
        if most_common and most_common[0][1] >= OSCILLATION_THRESHOLD:
            logger.warning(
                "检测到工具震荡: %s 出现 %d/%d 次",
                most_common[0][0], most_common[0][1], OSCILLATION_WINDOW,
            )
            return True

        # 检查交替模式（A, B, A, B, A, B）
        if len(recent) >= 4:
            # 检查是否为 2 个工具的交替
            unique = list(dict.fromkeys(recent))  # 保持顺序去重
            if len(unique) == 2:
                # 重建理想交替序列并比较
                expected = []
                for i in range(len(recent)):
                    expected.append(unique[i % 2])
                if recent == expected:
                    logger.warning("检测到交替震荡: %s ↔ %s", unique[0], unique[1])
                    return True

        return False

    # ----------------------------------------------------------------
    # 进展评估
    # ----------------------------------------------------------------

    def should_assess_progress(self) -> bool:
        """
        判断是否需要进行进展评估

        每 PROGRESS_ASSESS_INTERVAL 轮触发一次。

        Returns:
            bool: 需要评估返回 True
        """
        if self._last_assessment_round == 0:
            self._last_assessment_round = self.iteration_count
            return False
        return (
            self.iteration_count - self._last_assessment_round
            >= PROGRESS_ASSESS_INTERVAL
        )

    def record_assessment(self, confidence: float) -> None:
        """
        记录进展评估结果

        Args:
            confidence: 完成度置信度（0.0 ~ 1.0）
        """
        self._last_assessment_round = self.iteration_count
        self._confidence = confidence
        logger.debug("进展评估: round=%d confidence=%.2f",
                     self.iteration_count, confidence)

    async def assess_progress(
        self,
        llm: Any,
        messages: list[dict[str, Any]],
        goal: str = "",
    ) -> float:
        """
        调用 LLM 自评完成度

        Args:
            llm: LLM 接口实例
            messages: 当前消息列表
            goal: 任务目标

        Returns:
            float: 完成度置信度（0.0 ~ 1.0）
        """
        if not self.should_assess_progress():
            return self._confidence

        prompt = (
            f"请评估当前任务的完成度（0-100）。\n"
            f"任务目标: {goal}\n"
            f"已迭代 {self.iteration_count} 轮。\n"
            f"请只返回一个 0-100 之间的整数，表示完成百分比。"
        )

        try:
            from agent.llm import LLMResponse
            response: LLMResponse = await llm(
                messages + [{"role": "user", "content": prompt}],
            )
            content = (response.content or "").strip()
            # 提取数字
            import re
            numbers = re.findall(r"\d+", content)
            if numbers:
                confidence = max(0.0, min(100.0, float(numbers[0]))) / 100.0
                self.record_assessment(confidence)
                return confidence
        except Exception as e:
            logger.warning("进展评估 LLM 调用失败: %s", e)

        self.record_assessment(self._confidence)
        return self._confidence

    # ----------------------------------------------------------------
    # 重置
    # ----------------------------------------------------------------

    def reset(self) -> None:
        """重置所有状态（用于新任务）"""
        self.iteration_count = 0
        self.token_count = 0
        self.start_time = None
        self._exhausted_reason = None
        self._tool_history.clear()
        self._last_assessment_round = 0
        self._confidence = 1.0
        logger.debug("迭代预算已重置")


def check_runaway(
    iteration_count: int,
    tool_history: list[str],
    consecutive_same: int = 5,
) -> str | None:
    """
    检查是否失控（同一工具连续调用过多次）

    与 IterationBudget.has_oscillation() 互补：
    - has_oscillation 检测窗口内高频/交替
    - check_runaway 检测连续同一工具

    Args:
        iteration_count: 当前迭代次数
        tool_history: 工具调用历史
        consecutive_same: 连续调用同一工具的最大允许次数

    Returns:
        str | None: 失控原因描述，None 表示正常
    """
    if len(tool_history) < consecutive_same:
        return None

    recent = tool_history[-consecutive_same:]
    if len(set(recent)) == 1 and recent[0] != "":
        return f"连续 {consecutive_same} 次调用同一工具: {recent[0]}"

    return None
