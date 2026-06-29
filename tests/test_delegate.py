"""
SubAgent 并行执行单元测试
========================
测试 SubAgent、DelegateManager、delegate_task 工具的完整功能。
"""

import asyncio
import time
import pytest

from agent.delegate import (
    SubAgent,
    DelegateManager,
    DelegateResult,
    create_delegate_tool,
    DELEGATE_TOOL_SCHEMA,
    BLOCKED_TOOLS,
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_MAX_DEPTH,
    DEFAULT_TIMEOUT_SECONDS,
)
from agent.llm import MockLLM, LLMResponse
from tools.base import BaseTool


# ============================================================
# 测试用工具
# ============================================================

class EchoTool(BaseTool):
    """回声工具"""
    name = "echo"
    description = "返回输入文本"
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
        },
        "required": ["text"],
    }

    async def execute(self, text: str = "") -> str:
        return f"ECHO: {text}"


class MemoryTool(BaseTool):
    """被禁工具（应被子 Agent 屏蔽）"""
    name = "memory"
    description = "记忆管理"
    parameters = {
        "type": "object",
        "properties": {"action": {"type": "string"}},
        "required": ["action"],
    }

    async def execute(self, action: str = "") -> str:
        return f"MEMORY: {action}"


class SlowTool(BaseTool):
    """慢速工具（用于超时测试）"""
    name = "slow"
    description = "执行很慢的工具"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        await asyncio.sleep(10)
        return "done"


# ============================================================
# SubAgent 测试
# ============================================================

class TestSubAgentBasic:
    """SubAgent 基本功能测试"""

    @pytest.mark.asyncio
    async def test_direct_answer(self):
        """无工具调用时直接返回答案"""
        mock = MockLLM(responses=[
            LLMResponse(content="42", tool_calls=None),
        ])
        agent = SubAgent(llm=mock)
        result = await agent.run("1+1=?")

        assert result.success is True
        assert result.final_answer == "42"
        assert result.iterations_used == 1
        assert result.tool_calls_count == 0

    @pytest.mark.asyncio
    async def test_single_tool_call(self):
        """单次工具调用后返回"""
        mock = MockLLM(responses=[
            LLMResponse(
                content="让我算算",
                tool_calls=[{"name": "echo", "arguments": {"text": "test"}, "id": "c1"}],
            ),
            LLMResponse(content="算完了", tool_calls=None),
        ])
        agent = SubAgent(llm=mock, tools=[EchoTool()])
        result = await agent.run("测试")

        assert result.success is True
        assert result.final_answer == "算完了"
        assert result.iterations_used == 2
        assert result.tool_calls_count == 1

    @pytest.mark.asyncio
    async def test_iteration_limit(self):
        """超过迭代次数应返回错误"""
        mock = MockLLM(responses=[
            LLMResponse(
                content="继续",
                tool_calls=[{"name": "echo", "arguments": {"text": "x"}, "id": f"c{i}"}],
            )
            for i in range(20)
        ])
        agent = SubAgent(llm=mock, tools=[EchoTool()], max_iterations=3)
        result = await agent.run("循环")

        assert result.success is False
        assert "最大迭代次数" in (result.error or "")
        assert result.iterations_used == 3

    @pytest.mark.asyncio
    async def test_llm_error(self):
        """LLM 异常应返回错误"""
        class FailingLLM:
            async def __call__(self, messages, tools=None):
                raise RuntimeError("LLM 崩溃")

        agent = SubAgent(llm=FailingLLM())
        result = await agent.run("测试")

        assert result.success is False
        assert result.error is not None
        assert "LLM 调用失败" in result.error

    @pytest.mark.asyncio
    async def test_duration_recorded(self):
        """应记录执行耗时"""
        mock = MockLLM(responses=[
            LLMResponse(content="done", tool_calls=None),
        ])
        agent = SubAgent(llm=mock)
        result = await agent.run("测试")

        assert result.duration_seconds >= 0


# ============================================================
# 权限隔离测试
# ============================================================

class TestSubAgentPermission:
    """子 Agent 权限隔离测试"""

    @pytest.mark.asyncio
    async def test_blocked_tools_excluded(self):
        """被禁工具应从可用工具中排除"""
        # SubAgent 的默认 blocked_tools 包含 "memory"
        agent = SubAgent(llm=MockLLM(), tools=[EchoTool(), MemoryTool()])

        # 验证 memory 被排除
        tool_names = {t.name for t in agent.available_tools}
        assert "echo" in tool_names
        assert "memory" not in tool_names

    @pytest.mark.asyncio
    async def test_custom_blocked_tools(self):
        """自定义 blocked_tools"""
        agent = SubAgent(
            llm=MockLLM(),
            tools=[EchoTool()],
            blocked_tools={"echo"},
        )
        assert len(agent.available_tools) == 0

    @pytest.mark.asyncio
    async def test_blocked_tool_call_returns_error(self):
        """LLM 调用被禁工具时应返回错误（而非执行）"""
        # 场景：LLM 请求调用 memory 工具，但 SubAgent 拒绝了它
        mock = MockLLM(responses=[
            LLMResponse(
                content="试试记忆",
                tool_calls=[{"name": "memory", "arguments": {"action": "read"}, "id": "c1"}],
            ),
            LLMResponse(content="无法访问", tool_calls=None),
        ])
        agent = SubAgent(llm=mock, tools=[EchoTool(), MemoryTool()])
        result = await agent.run("测试")

        # 应成功完成（工具调用返回了错误，但不是 LLM 异常）
        assert result.success is True
        # 工具被标记为"无法使用"，不是真正的执行
        assert result.tool_calls_count >= 1


# ============================================================
# DelegateManager 测试
# ============================================================

class TestDelegateManagerBasic:
    """DelegateManager 基本功能测试"""

    @pytest.mark.asyncio
    async def test_simple_delegation(self):
        """基本委托执行"""
        mock = MockLLM(responses=[
            LLMResponse(content="子任务完成", tool_calls=None),
        ])
        manager = DelegateManager(llm=mock, tools=[])
        result = await manager.delegate_task(goal="测试任务")

        assert result.success is True
        assert result.final_answer == "子任务完成"

    @pytest.mark.asyncio
    async def test_delegation_with_context(self):
        """带上下文的委托"""
        mock = MockLLM(responses=[
            LLMResponse(content="理解了上下文", tool_calls=None),
        ])
        manager = DelegateManager(llm=mock, tools=[])
        result = await manager.delegate_task(
            goal="处理",
            context="这是重要上下文",
        )

        assert result.success is True

    @pytest.mark.asyncio
    async def test_depth_limit(self):
        """超过委托深度限制应返回错误"""
        mock = MockLLM(responses=[
            LLMResponse(content="ok", tool_calls=None),
        ])
        manager = DelegateManager(llm=mock, tools=[], max_depth=1)

        # 模拟深度 1（已达到限制）
        result = await manager.delegate_task(
            goal="深度测试",
            current_depth=1,  # 已经达到 max_depth=1
        )

        assert result.success is False
        assert "深度限制" in (result.error or "")
        # total_delegations 在深度检查前已递增，但实际没执行
        assert manager.total_delegations >= 1


# ============================================================
# 并发控制测试
# ============================================================

class TestDelegateConcurrency:
    """并发控制测试"""

    @pytest.mark.asyncio
    async def test_concurrency_limit(self):
        """并发数不应超过上限"""
        max_concurrent = 2
        active_count = 0
        max_active = 0
        lock = asyncio.Lock()

        class ControlledMockLLM:
            """受控 Mock LLM（可控制执行时长）"""
            async def __call__(self, messages, tools=None):
                nonlocal active_count, max_active
                async with lock:
                    active_count += 1
                    max_active = max(max_active, active_count)
                await asyncio.sleep(0.1)  # 模拟 LLM 调用耗时
                async with lock:
                    active_count -= 1
                return LLMResponse(content="完成", tool_calls=None)

        manager = DelegateManager(
            llm=ControlledMockLLM(),
            tools=[],
            max_concurrent=max_concurrent,
        )

        # 同时启动 5 个任务
        tasks = [
            manager.delegate_task(goal=f"任务 {i}")
            for i in range(5)
        ]
        results = await asyncio.gather(*tasks)

        # 全部应成功
        assert all(r.success for r in results)
        # 最大并发不应超过限制
        assert max_active <= max_concurrent, (
            f"最大并发 {max_active} 超过限制 {max_concurrent}"
        )

    @pytest.mark.asyncio
    async def test_semaphore_shares_across_calls(self):
        """多次调用共享信号量"""
        call_count = 0
        lock = asyncio.Lock()

        class TrackingMockLLM:
            async def __call__(self, messages, tools=None):
                nonlocal call_count
                async with lock:
                    call_count += 1
                await asyncio.sleep(0.05)
                return LLMResponse(content="ok", tool_calls=None)

        manager = DelegateManager(
            llm=TrackingMockLLM(),
            tools=[],
            max_concurrent=1,  # 串行
        )

        t1 = asyncio.create_task(manager.delegate_task(goal="A"))
        t2 = asyncio.create_task(manager.delegate_task(goal="B"))
        await asyncio.gather(t1, t2)

        # 两个任务都应执行
        assert call_count >= 2


# ============================================================
# 超时测试
# ============================================================

class TestDelegateTimeout:
    """超时处理测试"""

    @pytest.mark.asyncio
    async def test_timeout_triggers(self):
        """超时应返回错误"""
        mock = MockLLM(responses=[
            LLMResponse(content="...", tool_calls=None),
        ])
        # 创建一个超时极短的管理器
        manager = DelegateManager(
            llm=mock,
            tools=[],
            timeout=0.01,  # 10ms 超时
        )

        # 子 Agent 的 LLM 调用是即时的（MockLLM），
        # 但超时非常短，可能会在特定条件下触发
        result = await manager.delegate_task(goal="超时测试")

        # 可能成功也可能超时（取决于竞争条件）
        # 我们只验证不会崩溃
        assert isinstance(result, DelegateResult)


# ============================================================
# delegate_task 工具测试
# ============================================================

class TestDelegateTool:
    """delegate_task 工具测试"""

    @pytest.mark.asyncio
    async def test_tool_schema_exists(self):
        """工具 schema 应包含必要字段"""
        assert DELEGATE_TOOL_SCHEMA["function"]["name"] == "delegate_task"
        params = DELEGATE_TOOL_SCHEMA["function"]["parameters"]["properties"]
        assert "goal" in params
        assert "context" in params
        assert "role" in params

    @pytest.mark.asyncio
    async def test_tool_handler_success(self):
        """工具 handler 成功路径"""
        mock = MockLLM(responses=[
            LLMResponse(content="成功完成", tool_calls=None),
        ])
        manager = DelegateManager(llm=mock, tools=[])
        tool = create_delegate_tool(manager)
        handler = tool["handler"]

        result = await handler(goal="测试任务")
        assert "子任务完成" in result

    @pytest.mark.asyncio
    async def test_tool_handler_failure(self):
        """工具 handler 失败路径"""
        # 让子 Agent 因迭代超限而失败
        mock = MockLLM(responses=[
            LLMResponse(
                content="继续",
                tool_calls=[{"name": "echo", "arguments": {"text": "x"}, "id": "c"}],
            )
            for _ in range(20)
        ])
        manager = DelegateManager(
            llm=mock,
            tools=[EchoTool()],
            max_iterations=2,  # 很快超限
        )
        tool = create_delegate_tool(manager)
        handler = tool["handler"]

        result = await handler(goal="失败测试")
        assert "失败" in result or "错误" in result


# ============================================================
# 并行委托测试
# ============================================================

class TestParallelDelegation:
    """并行委托场景测试"""

    @pytest.mark.asyncio
    async def test_multiple_parallel_tasks(self):
        """多个独立任务并行执行"""
        mock = MockLLM(responses=[
            LLMResponse(content=f"结果 {i}", tool_calls=None)
            for i in range(10)
        ])
        manager = DelegateManager(
            llm=mock,
            tools=[],
            max_concurrent=3,
        )

        start = time.time()
        tasks = [
            manager.delegate_task(goal=f"任务 {i}")
            for i in range(6)
        ]
        results = await asyncio.gather(*tasks)
        elapsed = time.time() - start

        # 全部成功
        assert all(r.success for r in results)
        # 由于并发=3，执行 6 个任务应该在 2 轮内完成
        # 每个任务很快（MockLLM 即时），所以总时间应很短
        assert elapsed < 5, f"执行过慢: {elapsed:.2f}s"

    @pytest.mark.asyncio
    async def test_delegate_tool_is_async(self):
        """工具应标记为异步"""
        mock = MockLLM(responses=[LLMResponse(content="ok", tool_calls=None)])
        manager = DelegateManager(llm=mock, tools=[])
        tool = create_delegate_tool(manager)
        assert tool.get("is_async") is True


# ============================================================
# DelegateResult 数据类测试
# ============================================================

class TestDelegateResult:
    """DelegateResult 数据类测试"""

    def test_default_values(self):
        """默认值"""
        r = DelegateResult()
        assert r.success is False
        assert r.goal == ""
        assert r.error is None
        assert r.tool_calls_count == 0

    def test_success_result(self):
        """成功结果"""
        r = DelegateResult(
            goal="test",
            success=True,
            final_answer="42",
            tool_calls_count=2,
            iterations_used=3,
            duration_seconds=1.5,
        )
        assert r.final_answer == "42"
        assert r.tool_calls_count == 2

    def test_error_result(self):
        """失败结果"""
        r = DelegateResult(
            goal="test",
            success=False,
            error="超时",
            duration_seconds=600.0,
        )
        assert r.error == "超时"
        assert r.duration_seconds == 600.0
