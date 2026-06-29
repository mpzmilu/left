"""
AgentLoop 单元测试
=================
测试 ReAct 主循环的核心路径：
1. 无工具调用时直接返回文本
2. 单次工具调用流程（Think → Act → Observe → Final）
3. 连续空响应终止
"""

import pytest
from agent.loop import AgentLoop
from agent.types import (
    ThinkingState,
    ToolCallState,
    ToolResultState,
    FinalState,
    ErrorState,
)
from agent.llm import MockLLM, LLMResponse
from tools.base import BaseTool


# ============================================================
# 辅助工具
# ============================================================

class EchoTool(BaseTool):
    """测试用回声工具，返回输入文本"""
    name = "echo"
    description = "回声工具，返回输入的文本内容"
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "要回显的文本"},
        },
        "required": ["text"],
    }

    async def execute(self, text: str = "") -> str:
        return f"ECHO: {text}"


class FailTool(BaseTool):
    """测试用失败工具，执行时总是抛出异常"""
    name = "fail_tool"
    description = "总是失败的工具"
    parameters = {
        "type": "object",
        "properties": {},
    }

    async def execute(self, **kwargs) -> str:
        raise RuntimeError("工具执行异常")


# ============================================================
# Test 1: 无工具调用时直接返回文本
# ============================================================

class TestNoToolCall:
    """无工具调用场景：LLM 直接返回最终回复"""

    @pytest.mark.asyncio
    async def test_direct_text_response(self):
        """LLM 无 tool_calls 时，直接 yield FinalState 结束"""
        mock_llm = MockLLM(responses=[
            LLMResponse(content="你好！我是助手。", tool_calls=None),
        ])
        loop = AgentLoop(llm=mock_llm, max_iterations=5)

        states = []
        async for state in loop.run("你好"):
            states.append(state)

        # 预期：thinking → final
        assert len(states) == 2, f"预期 2 个状态，实际 {len(states)}"
        assert isinstance(states[0], ThinkingState), "第一个状态应为 ThinkingState"
        assert isinstance(states[1], FinalState), "最后一个状态应为 FinalState"
        assert states[1].content == "你好！我是助手。"
        assert states[1].iteration == 1

    @pytest.mark.asyncio
    async def test_preserves_system_prompt(self):
        """验证 system_prompt 被正确传入 LLM"""
        mock_llm = MockLLM(responses=[
            LLMResponse(content="明白", tool_calls=None),
        ])
        loop = AgentLoop(llm=mock_llm)

        async for _ in loop.run("你好", system_prompt="你是助手"):
            if _.type == "final":
                break

        # 验证第一条消息是 system
        assert len(mock_llm.messages_history) >= 1
        first_call_messages = mock_llm.messages_history[0]
        assert first_call_messages[0]["role"] == "system"
        assert first_call_messages[0]["content"] == "你是助手"
        assert first_call_messages[1]["role"] == "user"


# ============================================================
# Test 2: 单次工具调用流程
# ============================================================

class TestSingleToolCall:
    """单次工具调用场景：LLM → 调用工具 → 获取结果 → 生成最终回复"""

    @pytest.mark.asyncio
    async def test_single_tool_call_flow(self):
        """
        完整工具调用链路：
        thinking → tool_call → tool_result → thinking → final
        """
        mock_llm = MockLLM(responses=[
            LLMResponse(
                content="让我查一下",
                tool_calls=[{"name": "echo", "arguments": {"text": "hello"}, "id": "call_1"}],
            ),
            LLMResponse(content="查到了: hello", tool_calls=None),
        ])
        loop = AgentLoop(llm=mock_llm, tools=[EchoTool()], max_iterations=5)

        states = []
        async for state in loop.run("回声"):
            states.append(state)

        # 预期 5 个状态
        assert len(states) == 5, f"预期 5 个状态，实际 {len(states)}: {[s.type for s in states]}"

        # 验证状态序列
        assert isinstance(states[0], ThinkingState), "状态 0: ThinkingState"
        assert isinstance(states[1], ToolCallState), "状态 1: ToolCallState"
        assert isinstance(states[2], ToolResultState), "状态 2: ToolResultState"
        assert isinstance(states[3], ThinkingState), "状态 3: ThinkingState"
        assert isinstance(states[4], FinalState), "状态 4: FinalState"

        # 验证 ToolCallState
        tc_state: ToolCallState = states[1]  # type: ignore
        assert tc_state.tool_name == "echo"
        assert tc_state.tool_args == {"text": "hello"}
        assert tc_state.tool_call_id == "call_1"

        # 验证 ToolResultState
        tr_state: ToolResultState = states[2]  # type: ignore
        assert tr_state.tool_name == "echo"
        assert tr_state.result == "ECHO: hello"

        # 验证 FinalState
        final: FinalState = states[4]  # type: ignore
        assert final.content == "查到了: hello"
        assert final.iteration == 2  # 第二次迭代

    @pytest.mark.asyncio
    async def test_tool_execution_error_returns_result(self):
        """工具执行异常时，错误信息作为结果返回"""
        mock_llm = MockLLM(responses=[
            LLMResponse(
                content="调用工具",
                tool_calls=[{"name": "fail_tool", "arguments": {}, "id": "call_err"}],
            ),
            LLMResponse(content="工具失败了", tool_calls=None),
        ])
        loop = AgentLoop(llm=mock_llm, tools=[FailTool()], max_iterations=5)

        states = []
        async for state in loop.run("失败"):
            states.append(state)

        assert len(states) == 5
        tr_state: ToolResultState = states[2]  # type: ignore
        assert "工具执行错误" in tr_state.result
        assert "fail_tool" in tr_state.result
        assert "工具执行异常" in tr_state.result

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self):
        """LLM 调用了未注册的工具时，返回错误信息"""
        mock_llm = MockLLM(responses=[
            LLMResponse(
                content="调用未知工具",
                tool_calls=[{"name": "non_existent", "arguments": {}, "id": "call_x"}],
            ),
            LLMResponse(content="工具不存在，已处理", tool_calls=None),
        ])
        loop = AgentLoop(llm=mock_llm, tools=[], max_iterations=5)

        states = []
        async for state in loop.run("调用未知工具"):
            states.append(state)

        assert len(states) == 5
        tr_state: ToolResultState = states[2]  # type: ignore
        assert "未找到工具" in tr_state.result
        assert "non_existent" in tr_state.result


# ============================================================
# Test 3: 连续空响应终止
# ============================================================

class TestEmptyResponse:
    """连续空响应时循环终止"""

    @pytest.mark.asyncio
    async def test_two_consecutive_empty_responses_terminates(self):
        """连续 2 次空响应（无内容、无 tool_calls）→ yield ErrorState 并终止"""
        mock_llm = MockLLM(responses=[
            LLMResponse(content="", tool_calls=None),
            LLMResponse(content="", tool_calls=None),
        ])
        loop = AgentLoop(llm=mock_llm, max_empty_responses=2, max_iterations=10)

        states = []
        async for state in loop.run("你好"):
            states.append(state)

        # 预期：thinking(1) → thinking(2) → error
        assert len(states) == 3, f"预期 3 个状态，实际 {len(states)}: {[s.type for s in states]}"
        assert isinstance(states[0], ThinkingState)
        assert isinstance(states[1], ThinkingState)  # 第二次迭代仍然是 thinking
        assert isinstance(states[2], ErrorState), "最后一个状态应为 ErrorState"

        err: ErrorState = states[2]  # type: ignore
        assert "空响应" in err.error
        assert err.recoverable is False  # 不可恢复

    @pytest.mark.asyncio
    async def test_empty_response_recovery(self):
        """空响应后 LLM 正常回复，应继续执行（空响应计数归零）"""
        mock_llm = MockLLM(responses=[
            LLMResponse(content="", tool_calls=None),           # 空1
            LLMResponse(content="你好！", tool_calls=None),     # 正常
        ])
        loop = AgentLoop(llm=mock_llm, max_empty_responses=3, max_iterations=10)

        states = []
        async for state in loop.run("你好"):
            states.append(state)

        # 空1→计数1(继续)→正常→final
        # thinking(iter1) → thinking(iter2) → final(iter2)
        assert len(states) == 3, f"预期 3 个状态，实际 {len(states)}: {[s.type for s in states]}"
        assert isinstance(states[0], ThinkingState)
        assert isinstance(states[1], ThinkingState)  # 空响应的 thinking
        assert isinstance(states[2], FinalState)
        assert states[2].content == "你好！"
        assert states[2].iteration == 2  # 第二次迭代产生 final

    @pytest.mark.asyncio
    async def test_empty_response_count_resets_after_success(self):
        """正常回复（含工具调用）后空响应计数应归零"""
        mock_llm = MockLLM(responses=[
            LLMResponse(content="", tool_calls=None),                # 空1 → count=1
            LLMResponse(
                content="调用工具",
                tool_calls=[{"name": "echo", "arguments": {"text": "x"}, "id": "c1"}],
            ),                                                       # 正常(工具) → count=0, 继续循环
            LLMResponse(content="", tool_calls=None),                # 空1 → count=1
            LLMResponse(content="", tool_calls=None),                # 空2 → count=2 → 终止
        ])
        loop = AgentLoop(llm=mock_llm, tools=[EchoTool()], max_empty_responses=2, max_iterations=10)

        states = []
        async for state in loop.run("你好"):
            states.append(state)

        # T(1) → T(2) → TC → TR → T(3) → T(4) → Error
        assert len(states) == 7, f"预期 7 个状态，实际 {len(states)}: {[s.type for s in states]}"
        assert isinstance(states[-1], ErrorState)
        assert "空响应" in states[-1].error


# ============================================================
# Test 4: 迭代预算控制
# ============================================================

class TestIterationBudget:
    """迭代次数超限时终止"""

    @pytest.mark.asyncio
    async def test_exceeds_max_iterations(self):
        """超过最大迭代次数时 yield ErrorState 并终止"""
        # LLM 持续返回 tool_calls，永不返回最终回复
        mock_llm = MockLLM(responses=[
            LLMResponse(
                content="继续",
                tool_calls=[{"name": "echo", "arguments": {"text": "x"}, "id": f"call_{i}"}],
            )
            for i in range(20)  # 准备足够多的响应
        ])
        loop = AgentLoop(llm=mock_llm, tools=[EchoTool()], max_iterations=3)

        states = []
        async for state in loop.run("循环"):
            states.append(state)

        # 3 次迭代内没有 final → error
        last = states[-1]
        assert isinstance(last, ErrorState), f"最后一个状态应为 ErrorState，实际 {type(last).__name__}"
        assert "最大迭代次数" in last.error
        assert last.recoverable is False
        assert last.iteration == 3


# ============================================================
# Test 5: API 重试机制
# ============================================================

class TestRetryMechanism:
    """API 调用失败后的重试机制"""

    @pytest.mark.asyncio
    async def test_retry_on_api_failure(self):
        """API 首次失败，重试后成功"""
        class FlakyMockLLM:
            """前 n 次失败，后续成功"""
            def __init__(self):
                self.call_count = 0

            async def __call__(self, messages, tools=None):
                self.call_count += 1
                if self.call_count <= 2:
                    raise ConnectionError("模拟网络错误")
                return LLMResponse(content="重试后成功", tool_calls=None)

        loop = AgentLoop(llm=FlakyMockLLM(), max_retries=3)

        states = []
        async for state in loop.run("测试重试"):
            states.append(state)

        # 前 2 次失败（重试），第 3 次成功 → final
        assert isinstance(states[-1], FinalState)
        assert states[-1].content == "重试后成功"

    @pytest.mark.asyncio
    async def test_all_retries_fail(self):
        """所有重试均失败 → yield ErrorState 但继续循环"""
        class AlwaysFailLLM:
            async def __call__(self, messages, tools=None):
                raise RuntimeError("总是失败")

        loop = AgentLoop(llm=AlwaysFailLLM(), max_retries=2, max_iterations=3)

        states = []
        async for state in loop.run("测试全失败"):
            states.append(state)

        # 每次迭代都 yield ErrorState(recoverable=True) 并继续
        error_states = [s for s in states if isinstance(s, ErrorState)]
        assert len(error_states) >= 2  # 至少前 2 次迭代都出错（第 3 次可能超限）
        for err in error_states:
            if err.iteration < 3:  # 超限前的错误
                assert err.recoverable is True
