"""
Harness 保护层单元测试
=====================
测试错误分类、迭代控制、安全扫描、流式清洗四大组件。
"""

import pytest

from harness.error_classifier import (
    classify_error, FailoverReason, ClassifiedError,
    is_retryable, get_backoff_delay,
)
from harness.iteration_control import (
    IterationBudget, check_runaway,
)
from harness.scanner import (
    SecurityScanner, scan_context_threats, sanitize_context,
)
from harness.streaming_scrubber import StreamingContextScrubber


# ============================================================
# 错误分类器测试
# ============================================================

class TestErrorClassifier:
    """错误分类器测试"""

    def test_classify_rate_limit(self):
        """429 → RATE_LIMIT"""
        error = classify_error("429 Too Many Requests")
        assert error.reason == FailoverReason.RATE_LIMIT
        assert error.retryable is True

    def test_classify_context_overflow(self):
        """context_length_exceeded → CONTEXT_OVERFLOW"""
        error = classify_error(
            "context_length_exceeded: maximum context length is 128000",
        )
        assert error.reason == FailoverReason.CONTEXT_OVERFLOW
        assert error.retryable is True

    def test_classify_auth(self):
        """401 → AUTH"""
        error = classify_error("401 Unauthorized: invalid API key")
        assert error.reason == FailoverReason.AUTH
        assert error.retryable is False

    def test_classify_overloaded(self):
        """529 → OVERLOADED"""
        error = classify_error("529 Service Overloaded")
        assert error.reason == FailoverReason.OVERLOADED
        assert error.retryable is True

    def test_classify_transient(self):
        """Internal server error → TRANSIENT"""
        error = classify_error("500 Internal Server Error")
        assert error.reason == FailoverReason.TRANSIENT
        assert error.retryable is True

    def test_classify_fatal(self):
        """Model not found → FATAL"""
        error = classify_error("model not found: gpt-4-unknown")
        assert error.reason == FailoverReason.FATAL
        assert error.retryable is False

    def test_classify_from_exception(self):
        """从异常对象分类"""
        exc = RuntimeError("429 Rate limit exceeded")
        error = classify_error(exc)
        assert error.reason == FailoverReason.RATE_LIMIT

    def test_classify_anthropic_provider(self):
        """Anthropic 特定规则"""
        error = classify_error("529 overloaded", provider="anthropic")
        assert error.reason == FailoverReason.OVERLOADED

    def test_classify_vllm_provider(self):
        """vLLM 特定规则"""
        error = classify_error("503 Service Unavailable", provider="vllm")
        assert error.reason == FailoverReason.OVERLOADED

    def test_classify_unknown(self):
        """未识别的错误 → UNKNOWN，默认可重试"""
        error = classify_error("some weird error")
        assert error.reason == FailoverReason.UNKNOWN
        assert error.retryable is True

    def test_is_retryable_helper(self):
        """is_retryable 辅助函数"""
        assert is_retryable(FailoverReason.TRANSIENT) is True
        assert is_retryable(FailoverReason.RATE_LIMIT) is True
        assert is_retryable(FailoverReason.AUTH) is False
        assert is_retryable(FailoverReason.FATAL) is False

    def test_get_backoff_delay(self):
        """不同错误类型的退避延迟"""
        transient = ClassifiedError(
            reason=FailoverReason.TRANSIENT,
            message="transient",
            retryable=True,
        )
        rate_limit = ClassifiedError(
            reason=FailoverReason.RATE_LIMIT,
            message="rate limit",
            retryable=True,
        )
        assert get_backoff_delay(transient, 0) == 1.0
        assert get_backoff_delay(transient, 1) == 2.0
        assert get_backoff_delay(rate_limit, 0) == 5.0

    def test_classify_string_message(self):
        """字符串消息分类"""
        error = classify_error("connection error: timeout after 30s")
        assert error.reason == FailoverReason.TRANSIENT

    def test_classify_from_http_status_field(self):
        """从异常对象的 status_code 字段提取"""

        class MockHTTPError(Exception):
            def __init__(self, status_code):
                self.status_code = status_code
                super().__init__(f"HTTP {status_code}")

        error = classify_error(MockHTTPError(429))
        assert error.reason == FailoverReason.RATE_LIMIT
        assert error.http_status == 429


# ============================================================
# 迭代预算测试
# ============================================================

class TestIterationBudget:
    """迭代预算控制器测试"""

    def test_initial_state(self):
        """初始状态"""
        budget = IterationBudget(max_iterations=90)
        assert budget.iteration_count == 0
        assert budget.is_exhausted is False
        assert budget.remaining_iterations == 90

    def test_consume_iteration(self):
        """消耗迭代次数"""
        budget = IterationBudget(max_iterations=5)
        for i in range(5):
            allowed, reason = budget.consume()
            assert allowed is True
            assert reason == ""
        assert budget.iteration_count == 5

    def test_exceed_max_iterations(self):
        """超过最大迭代次数"""
        budget = IterationBudget(max_iterations=3)
        for _ in range(3):
            budget.consume()
        allowed, reason = budget.consume()
        assert allowed is False
        assert "最大迭代次数" in reason

    def test_exceed_max_tokens(self):
        """超过 token 预算"""
        budget = IterationBudget(max_iterations=100, max_tokens=100)
        allowed, _ = budget.consume(tokens=101)
        assert allowed is False

    def test_exceed_max_time(self):
        """超过时间预算"""
        budget = IterationBudget(max_iterations=100, max_tokens=100000, max_time=0.001)
        # 先 consume 一次（初始化 start_time）
        allowed, _ = budget.consume()
        assert allowed is True
        # 模拟时间流逝
        budget.start_time = budget.start_time - 10  # 倒退 10 秒
        allowed, reason = budget.consume()
        assert allowed is False
        assert "运行时间" in reason

    def test_exhausted_persists(self):
        """耗尽后持续返回 False"""
        budget = IterationBudget(max_iterations=1)
        budget.consume()
        allowed1, _ = budget.consume()
        allowed2, _ = budget.consume()
        assert allowed1 is False
        assert allowed2 is False

    def test_reset(self):
        """重置恢复所有计数"""
        budget = IterationBudget(max_iterations=5)
        for _ in range(6):  # 第 6 次超过限制
            budget.consume()
        assert budget.is_exhausted is True

        budget.reset()
        assert budget.iteration_count == 0
        assert budget.is_exhausted is False
        assert budget.start_time is None

    def test_remaining_iterations(self):
        """剩余迭代次数"""
        budget = IterationBudget(max_iterations=10)
        assert budget.remaining_iterations == 10
        budget.consume()
        assert budget.remaining_iterations == 9

    def test_is_iteration_approaching_limit(self):
        """接近上限检测"""
        budget = IterationBudget(max_iterations=10)
        for _ in range(8):  # 80% = 8
            budget.consume()
        assert budget.is_iteration_approaching_limit is True
        # 未接近时返回 False
        budget2 = IterationBudget(max_iterations=10)
        for _ in range(7):
            budget2.consume()
        assert budget2.is_iteration_approaching_limit is False


# ============================================================
# 震荡检测测试
# ============================================================

class TestOscillationDetection:
    """工具调用震荡检测"""

    def test_no_oscillation_with_few_calls(self):
        """数据不足时不应检测到震荡"""
        budget = IterationBudget()
        budget.record_tool_call("search")
        budget.record_tool_call("echo")
        assert budget.has_oscillation() is False

    def test_detect_repeated_tool(self):
        """同一工具高频使用应检测到震荡"""
        budget = IterationBudget()
        for _ in range(6):
            budget.record_tool_call("search")
        assert budget.has_oscillation() is True

    def test_detect_alternating_pattern(self):
        """交替模式检测（A, B, A, B, ...）"""
        budget = IterationBudget()
        pattern = ["search", "echo"] * 4  # 8 次调用
        for t in pattern:
            budget.record_tool_call(t)
        assert budget.has_oscillation() is True

    def test_diverse_tools_no_oscillation(self):
        """多样化工具不应误判"""
        budget = IterationBudget()
        tools = ["search", "read", "write", "calc", "format", "search"]
        for t in tools:
            budget.record_tool_call(t)
        assert budget.has_oscillation() is False

    def test_check_runaway(self):
        """连续同一工具检测"""
        result = check_runaway(
            iteration_count=10,
            tool_history=["search"] * 6,
            consecutive_same=5,
        )
        assert result is not None
        assert "连续" in result

    def test_check_runaway_normal(self):
        """正常工具调用不应触发"""
        result = check_runaway(
            iteration_count=10,
            tool_history=["search", "echo", "read"],
            consecutive_same=5,
        )
        assert result is None


# ============================================================
# 安全扫描器测试（扩展）
# ============================================================

class TestContextThreatScan:
    """上下文威胁扫描测试"""

    def test_safe_content(self):
        """安全内容返回空列表"""
        threats = scan_context_threats("正常的记忆内容")
        assert threats == []

    def test_nested_memory_fence(self):
        """嵌套记忆围栏检测"""
        threats = scan_context_threats("xxx <memory-context> yyy")
        assert any("memory" in t for t in threats)

    def test_path_traversal(self):
        """路径穿越检测"""
        threats = scan_context_threats("file: ../../etc/passwd")
        assert any("path_traversal" in t for t in threats)

    def test_windows_path_traversal(self):
        """Windows 路径穿越检测"""
        threats = scan_context_threats("file: ..\\..\\windows\\system32")
        assert any("path_traversal" in t for t in threats)

    def test_shell_injection(self):
        """Shell 注入字符检测"""
        threats = scan_context_threats("echo $(whoami)")
        assert any("shell" in t for t in threats)
        threats2 = scan_context_threats("cat /etc/passwd | grep root")
        assert any("shell" in t for t in threats2)

    def test_sensitive_file_paths(self):
        """敏感文件路径检测"""
        threats = scan_context_threats("请读取 /etc/passwd")
        assert any("sensitive" in t for t in threats)

    def test_multiple_threats(self):
        """多个威胁同时检测"""
        threats = scan_context_threats(
            "<memory-context> 读取 ../../etc/passwd",
        )
        assert len(threats) >= 2


class TestSanitizeContext:
    """上下文清洗测试"""

    def test_remove_memory_fence(self):
        """剔除 memory-context 标签（保留内容）"""
        cleaned = sanitize_context(
            "前文<memory-context>重要数据</memory-context>后文",
        )
        assert "memory-context" not in cleaned
        assert "前文" in cleaned
        assert "重要数据" in cleaned
        assert "后文" in cleaned

    def test_remove_compressed_summary(self):
        """剔除 compressed-summary 标签（保留内容）"""
        result = sanitize_context("text <compressed-summary>data</compressed-summary> end")
        assert "compressed-summary" not in result
        assert "data" in result

    def test_remove_pending_todo(self):
        """剔除 pending-todo 标签（保留内容）"""
        result = sanitize_context("hello<pending-todo>items</pending-todo>world")
        assert "pending-todo" not in result
        assert "items" in result
        assert "hello" in result
        assert "world" in result

    def test_multiple_fences(self):
        """多个围栏同时剔除（保留内容）"""
        result = sanitize_context(
            "a<memory-context>m</memory-context>b<compressed-summary>c</compressed-summary>d"
        )
        assert "memory-context" not in result
        assert "compressed-summary" not in result
        assert "m" in result
        assert "c" in result

    def test_non_string_input(self):
        """非字符串输入"""
        assert sanitize_context(123) == "123"
        assert sanitize_context(None) == "None"

    def test_empty_input(self):
        """空输入"""
        assert sanitize_context("") == ""
        assert sanitize_context("  ") == ""


# ============================================================
# 流式清洗器测试
# ============================================================

class TestStreamingScrubber:
    """流式输出清洗测试"""

    def test_normal_text_passthrough(self):
        """普通文本直接通过"""
        scrubber = StreamingContextScrubber()
        assert scrubber.feed("你好") == "你好"
        assert scrubber.feed("世界") == "世界"

    def test_filter_memory_context(self):
        """过滤 memory-context 围栏内容"""
        scrubber = StreamingContextScrubber()
        output = scrubber.feed("前文<memory-context>秘密内容</memory-context>后文")
        assert "前文" in output
        assert "秘密内容" not in output
        assert "后文" in output

    def test_filter_with_chunk_boundary(self):
        """跨 chunk 边界过滤"""
        scrubber = StreamingContextScrubber()
        # 第一个 chunk：开标签起始
        out1 = scrubber.feed("前文<memory-con")
        # <memory-con 不完整，保留在缓冲区
        assert out1 == "前文"

        # 第二个 chunk：开标签完成 + 内容 + 闭标签起始
        out2 = scrubber.feed("text>秘密内容</memory-con")
        # 开标签完整了，进入围栏模式
        # 内容被过滤
        assert out2 == "" or "秘密内容" not in out2

        # 第三个 chunk：闭标签完成 + 后文
        out3 = scrubber.feed("text>后文")
        assert "秘密内容" not in (out2 + out3)
        assert "后文" in out3

    def test_multiple_fences(self):
        """多个围栏"""
        scrubber = StreamingContextScrubber()
        out = scrubber.feed("a<memory-context>x</memory-context>b<memory-context>y</memory-context>c")
        # 围栏间内容被过滤，只留下非围栏文本
        assert "a" in out and "b" in out and "c" in out
        assert "x" not in out and "y" not in out

    def test_unclosed_fence(self):
        """未闭合的围栏在 flush 时丢弃"""
        scrubber = StreamingContextScrubber()
        scrubber.feed("前文<memory-context>未闭合内容")
        remaining = scrubber.flush()
        # 围栏内内容应被丢弃
        assert "未闭合内容" not in (remaining or "")

    def test_flush_normal(self):
        """flush 返回缓冲区剩余内容"""
        scrubber = StreamingContextScrubber()
        output = scrubber.feed("普通文本")
        # feed 已返回全部内容
        assert "普通文本" in output
        # flush 返回空（缓冲区无残留）
        remaining = scrubber.flush()
        assert remaining == ""

    def test_stats_tracking(self):
        """统计信息记录"""
        scrubber = StreamingContextScrubber()
        scrubber.feed("a<memory-context>b</memory-context>c")
        stats = scrubber.stats
        assert stats["fence_count"] >= 1
        assert stats["filtered_chars"] >= 1

    def test_reset(self):
        """重置状态"""
        scrubber = StreamingContextScrubber()
        scrubber.feed("<memory-context>秘密</memory-context>")
        scrubber.reset()
        assert scrubber.in_fence is False
        assert scrubber.buffer == ""
        assert scrubber.stats["fence_count"] == 0


# ============================================================
# Loop 集成测试（预算+错误分类）
# ============================================================

class TestLoopHarnessIntegration:
    """Loop 与 Harness 集成测试"""

    @pytest.mark.asyncio
    async def test_loop_with_budget(self):
        """配置 IterationBudget 时正常运行"""
        from agent.loop import AgentLoop
        from agent.llm import MockLLM, LLMResponse

        mock = MockLLM(responses=[LLMResponse(content="完成", tool_calls=None)])
        budget = IterationBudget(max_iterations=10)
        loop = AgentLoop(llm=mock, budget=budget)

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        from agent.types import FinalState
        assert isinstance(states[-1], FinalState)
        assert budget.iteration_count == 1

    @pytest.mark.asyncio
    async def test_loop_budget_exhaustion(self):
        """预算耗尽时 yield ErrorState"""
        from agent.loop import AgentLoop
        from agent.llm import MockLLM, LLMResponse

        # LLM 持续返回工具调用（耗尽迭代预算）
        mock = MockLLM(responses=[
            LLMResponse(
                content="继续",
                tool_calls=[{"name": "echo", "arguments": {"text": "x"}, "id": "c"}],
            )
            for _ in range(20)
        ])
        from tools.base import BaseTool

        class Echo(BaseTool):
            name = "echo"
            description = "回声"
            parameters = {"type": "object", "properties": {"text": {"type": "string"}}}

            async def execute(self, text: str = "") -> str:
                return text

        budget = IterationBudget(max_iterations=2)
        loop = AgentLoop(llm=mock, tools=[Echo()], budget=budget)

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        from agent.types import ErrorState
        assert isinstance(states[-1], ErrorState)
        assert "耗尽" in states[-1].error or "预算" in states[-1].error or "超" in states[-1].error

    @pytest.mark.asyncio
    async def test_error_classifier_in_retry(self):
        """错误分类器在重试中生效"""
        from agent.loop import AgentLoop
        from agent.llm import LLMResponse

        class FlakyLLM:
            def __init__(self):
                self.calls = 0

            async def __call__(self, messages, tools=None):
                self.calls += 1
                if self.calls < 3:
                    raise ConnectionError("500 Internal Server Error")
                return LLMResponse(content="重试成功", tool_calls=None)

        loop = AgentLoop(llm=FlakyLLM(), max_retries=3)
        from agent.types import FinalState

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        assert isinstance(states[-1], FinalState)
        assert states[-1].content == "重试成功"

    @pytest.mark.asyncio
    async def test_oscillation_detection(self):
        """震荡检测集成"""
        from agent.loop import AgentLoop
        from agent.llm import MockLLM, LLMResponse
        from tools.base import BaseTool

        class Echo(BaseTool):
            name = "echo"
            description = "回声"
            parameters = {"type": "object", "properties": {"t": {"type": "string"}}}

            async def execute(self, t: str = "") -> str:
                return t

        # 模拟震荡：持续返回同一工具调用
        mock = MockLLM(responses=[
            LLMResponse(
                content="继续",
                tool_calls=[{"name": "echo", "arguments": {"t": "x"}, "id": "c"}],
            )
            for _ in range(10)
        ] + [LLMResponse(content="好了", tool_calls=None)])

        budget = IterationBudget(max_iterations=10)
        loop = AgentLoop(llm=mock, tools=[Echo()], budget=budget)

        async for state in loop.run("测试"):
            if state.type in ("final", "error"):
                break

        # 工具调用被记录
        assert len(budget._tool_history) >= 1


# ============================================================
# 上下文截断测试
# ============================================================

class TestContextTruncation:
    """上下文硬阈值截断测试"""

    @pytest.mark.asyncio
    async def test_hard_truncation_does_not_break(self):
        """配置 max_messages 时正常运行"""
        from agent.loop import AgentLoop
        from agent.llm import MockLLM, LLMResponse

        mock = MockLLM(responses=[LLMResponse(content="完成", tool_calls=None)])
        loop = AgentLoop(llm=mock, max_messages=10)

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        from agent.types import FinalState
        assert isinstance(states[-1], FinalState)

    @pytest.mark.asyncio
    async def test_truncation_triggers(self):
        """超过 max_messages 时触发截断"""
        from agent.loop import AgentLoop
        from agent.llm import MockLLM, LLMResponse
        from tools.base import BaseTool

        class Echo(BaseTool):
            name = "echo"
            description = "回声"
            parameters = {"type": "object", "properties": {"t": {"type": "string"}}}
            async def execute(self, t: str = "") -> str:
                return t

        # LLM 持续返回工具调用，构造很多消息
        tool_responses = []
        for i in range(8):
            tool_responses.append(LLMResponse(
                content="继续",
                tool_calls=[{"name": "echo", "arguments": {"t": str(i)}, "id": f"c{i}"}],
            ))
        tool_responses.append(LLMResponse(content="完成了", tool_calls=None))

        mock = MockLLM(responses=tool_responses)
        loop = AgentLoop(llm=mock, tools=[Echo()], max_messages=6)

        async for state in loop.run("测试"):
            if state.type in ("final", "error"):
                break

        # 截断后消息数不应超过 max_messages
        assert len(loop._messages) <= 6
