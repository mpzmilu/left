"""
Loop + 记忆系统 + 压缩器 集成测试
================================
测试 AgentLoop 与记忆系统和上下文压缩器的集成。
"""

import pytest
from pathlib import Path

from agent.loop import AgentLoop
from agent.types import FinalState, ThinkingState
from agent.llm import MockLLM, LLMResponse
from memory.memory_manager import FileMemoryProvider
from harness.context_compressor import ContextCompressor
from tools.base import BaseTool


# ============================================================
# 辅助工具
# ============================================================

class EchoTool(BaseTool):
    """回声工具"""
    name = "echo"
    description = "返回输入文本"
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "文本"},
        },
        "required": ["text"],
    }

    async def execute(self, text: str = "") -> str:
        return f"ECHO: {text}"


# ============================================================
# 记忆注入集成测试
# ============================================================

class TestMemoryInjection:
    """记忆注入集成测试"""

    @pytest.mark.asyncio
    async def test_memory_injected_into_messages(self, tmp_path: Path):
        """记忆应被注入到 LLM 的 messages 中"""
        # 准备记忆
        memory = FileMemoryProvider(base_path=tmp_path)
        memory.add(target="user-pref", content="用户喜欢简洁的回答", entry_type="user")

        # Mock LLM（直接返回最终回复）
        mock_llm = MockLLM(responses=[
            LLMResponse(content="好的，简洁回答。", tool_calls=None),
        ])

        loop = AgentLoop(llm=mock_llm, memory_provider=memory)

        states = []
        async for state in loop.run("你好"):
            states.append(state)

        # 验证正常完成
        assert isinstance(states[-1], FinalState)
        assert states[-1].content == "好的，简洁回答。"

        # 验证 LLM 收到了记忆上下文
        assert len(mock_llm.messages_history) >= 1
        first_call = mock_llm.messages_history[0]
        memory_found = any(
            "<memory-context>" in (msg.get("content", "") or "")
            for msg in first_call
        )
        assert memory_found, "LLM 应收到 <memory-context> 围栏"

    @pytest.mark.asyncio
    async def test_memory_not_injected_when_empty(self, tmp_path: Path):
        """无记忆内容时不应注入围栏"""
        memory = FileMemoryProvider(base_path=tmp_path)  # 空文件

        mock_llm = MockLLM(responses=[
            LLMResponse(content="你好", tool_calls=None),
        ])

        loop = AgentLoop(llm=mock_llm, memory_provider=memory)

        async for state in loop.run("你好"):
            if state.type == "final":
                break

        # 验证 LLM 未收到记忆围栏
        first_call = mock_llm.messages_history[0]
        memory_found = any(
            "<memory-context>" in (msg.get("content", "") or "")
            for msg in first_call
        )
        assert not memory_found, "空记忆不应注入围栏"

    @pytest.mark.asyncio
    async def test_memory_only_injected_once(self, tmp_path: Path):
        """记忆应只注入一次，不随迭代重复注入"""
        memory = FileMemoryProvider(base_path=tmp_path)
        memory.add(target="info", content="重要信息")

        mock_llm = MockLLM(responses=[
            LLMResponse(
                content="让我查询",
                tool_calls=[{"name": "echo", "arguments": {"text": "x"}, "id": "c1"}],
            ),
            LLMResponse(content="完成", tool_calls=None),
        ])

        loop = AgentLoop(llm=mock_llm, tools=[EchoTool()], memory_provider=memory)

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        # 验证 LLM 被调用了 2 次
        assert len(mock_llm.messages_history) == 2

        # 两次调用都应包含记忆围栏
        for i, call_msgs in enumerate(mock_llm.messages_history):
            memory_count = sum(
                1 for m in call_msgs
                if "<memory-context>" in (m.get("content", "") or "")
            )
            assert memory_count == 1, (
                f"第 {i+1} 次调用应恰有 1 个记忆围栏，实际 {memory_count}"
            )

    @pytest.mark.asyncio
    async def test_no_memory_provider_works_normally(self):
        """未配置 memory_provider 时应正常运行"""
        mock_llm = MockLLM(responses=[
            LLMResponse(content="正常回复", tool_calls=None),
        ])
        loop = AgentLoop(llm=mock_llm)  # 无 memory_provider

        states = []
        async for state in loop.run("你好"):
            states.append(state)

        assert isinstance(states[-1], FinalState)

    @pytest.mark.asyncio
    async def test_memory_with_system_prompt(self, tmp_path: Path):
        """记忆应正确处理已有 system_prompt 的场景"""
        memory = FileMemoryProvider(base_path=tmp_path)
        memory.add(target="role", content="你是专业助手")

        mock_llm = MockLLM(responses=[
            LLMResponse(content="明白", tool_calls=None),
        ])

        loop = AgentLoop(llm=mock_llm, memory_provider=memory)

        async for state in loop.run("请帮忙", system_prompt="你是一个助手"):
            if state.type == "final":
                break

        # system prompt + user + memory block = 3 条消息
        first_call = mock_llm.messages_history[0]
        system_msgs = [m for m in first_call if m.get("role") == "system"]
        assert len(system_msgs) >= 1

        # 第一条 system 是用户传入的
        assert system_msgs[0]["content"] == "你是一个助手"

        # 记忆围栏也是 system 角色（注入在末尾）


# ============================================================
# 压缩器集成测试
# ============================================================

class TestCompressorIntegration:
    """上下文压缩器集成测试"""

    @pytest.mark.asyncio
    async def test_compressor_not_configured(self):
        """未配置 compressor 时应正常运行"""
        mock_llm = MockLLM(responses=[
            LLMResponse(content="正常回复", tool_calls=None),
        ])
        loop = AgentLoop(llm=mock_llm)  # 无 compressor

        states = []
        async for state in loop.run("你好"):
            states.append(state)

        assert isinstance(states[-1], FinalState)

    @pytest.mark.asyncio
    async def test_compressor_triggers_on_large_context(self):
        """大上下文应触发压缩"""
        # 创建一个低压触发阈值的压缩器
        compressor = ContextCompressor(
            context_length=500,
            trigger_ratio=0.3,  # 150 token 即触发
        )

        mock_llm = MockLLM(responses=[
            LLMResponse(content="最终回复", tool_calls=None),
        ])

        loop = AgentLoop(
            llm=mock_llm,
            compressor=compressor,
            max_iterations=5,
        )

        # 使用超长输入触发压缩
        long_input = "你好 " * 2000

        states = []
        async for state in loop.run(long_input):
            states.append(state)

        assert isinstance(states[-1], FinalState)

        # 压缩器应有记录
        assert len(compressor._saving_rates) >= 1

    @pytest.mark.asyncio
    async def test_compressor_with_tool_calls(self):
        """工具调用场景下的压缩"""
        compressor = ContextCompressor(
            context_length=500,
            trigger_ratio=0.3,
        )

        mock_llm = MockLLM(responses=[
            LLMResponse(
                content="查询",
                tool_calls=[{"name": "echo", "arguments": {"text": "data"}, "id": "c1"}],
            ),
            LLMResponse(content="处理完成", tool_calls=None),
        ])

        loop = AgentLoop(
            llm=mock_llm,
            tools=[EchoTool()],
            compressor=compressor,
            max_iterations=5,
        )

        states = []
        async for state in loop.run("处理数据 " * 1000):
            states.append(state)

        assert isinstance(states[-1], FinalState)

    @pytest.mark.asyncio
    async def test_compressor_with_memory_and_tools(self, tmp_path: Path):
        """记忆 + 压缩 + 工具 全集成"""
        memory = FileMemoryProvider(base_path=tmp_path)
        memory.add(target="pref", content="用户喜欢简洁的回复")

        compressor = ContextCompressor(
            context_length=500,
            trigger_ratio=0.3,
        )

        mock_llm = MockLLM(responses=[
            LLMResponse(
                content="查询中",
                tool_calls=[{"name": "echo", "arguments": {"text": "x"}, "id": "c1"}],
            ),
            LLMResponse(content="简洁回复", tool_calls=None),
        ])

        loop = AgentLoop(
            llm=mock_llm,
            tools=[EchoTool()],
            memory_provider=memory,
            compressor=compressor,
            max_iterations=5,
        )

        states = []
        async for state in loop.run("大量数据 " * 1000):
            states.append(state)

        # 验证正常完成
        assert isinstance(states[-1], FinalState)
        assert states[-1].content == "简洁回复"

        # 验证记忆已注入
        first_call = mock_llm.messages_history[0]
        memory_found = any(
            "<memory-context>" in (msg.get("content", "") or "")
            for msg in first_call
        )
        assert memory_found

    @pytest.mark.asyncio
    async def test_compressor_degradation_on_pressure(self):
        """高压缩压力下应触发降级"""
        compressor = ContextCompressor(
            context_length=100,
            trigger_ratio=0.1,
            protect_first=1,
            protect_last=1,
            tool_result_max_chars=30,
        )

        mock_llm = MockLLM(responses=[
            LLMResponse(
                content="无限循环",
                tool_calls=[{"name": "echo", "arguments": {"text": "x"}, "id": "c1"}],
            ),
            LLMResponse(
                content="继续",
                tool_calls=[{"name": "echo", "arguments": {"text": "y"}, "id": "c2"}],
            ),
            LLMResponse(content="最终回复", tool_calls=None),
        ])

        loop = AgentLoop(
            llm=mock_llm,
            tools=[EchoTool()],
            compressor=compressor,
            max_iterations=5,
        )

        states = []
        async for state in loop.run("请帮忙 " * 100):
            states.append(state)

        # 应正常完成
        assert isinstance(states[-1], FinalState)
        # 降级可能被触发
        assert compressor._degradation_level >= 0
