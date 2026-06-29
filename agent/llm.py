"""
LLM 抽象接口层
=============
定义统一的 LLM 调用接口，支持：
- BaseLLM: 协议类，定义 LLM 接口规范
- OpenAILLM: 基于 OpenAI SDK 的实现
- LLMResponse: 标准响应格式

后续可扩展 Anthropic、本地模型等实现。
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """标准化的 LLM 响应格式"""
    content: str | None = None
    tool_calls: list[dict] | None = field(default_factory=list)
    # 每个 tool_call 格式: {"name": str, "arguments": dict, "id": str}


class BaseLLM(Protocol):
    """LLM 接口协议，所有 LLM 实现需遵循此接口"""

    async def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """
        调用 LLM

        Args:
            messages: 对话消息列表
            tools: OpenAI 格式的工具定义（可选）

        Returns:
            LLMResponse: 标准化响应
        """
        ...


class MockLLM:
    """模拟 LLM，用于测试和开发阶段"""

    def __init__(self, responses: list[LLMResponse] | None = None):
        """
        初始化 MockLLM

        Args:
            responses: 预定义的响应列表，按调用顺序依次返回
        """
        self.responses = responses or []
        self.call_count = 0
        self.messages_history: list[list[dict]] = []

    async def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """
        按顺序返回预定义的响应

        Args:
            messages: 对话消息列表（仅记录，不用于生成回复）
            tools: 工具定义（忽略）

        Returns:
            LLMResponse: 预设响应
        """
        self.messages_history.append(messages)
        if self.call_count < len(self.responses):
            resp = self.responses[self.call_count]
            self.call_count += 1
            return resp
        return LLMResponse(content="默认 Mock 回复", tool_calls=None)


class OpenAILLM:
    """
    基于 OpenAI SDK 的 LLM 实现

    使用 openai 库调用 GPT 系列模型（gpt-4o, gpt-4o-mini 等）
    """

    def __init__(
        self,
        model: str = "deepseek-v4-flash",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        """
        初始化 OpenAILLM

        Args:
            model: 模型名称（默认 deepseek-v4-flash）
            api_key: API 密钥（默认从环境变量 OPENAI_API_KEY 读取）
            base_url: 自定义 API 地址（兼容 OpenAI 格式的提供商）
            max_tokens: 最大生成 token 数
            temperature: 采样温度
        """
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """
        调用 OpenAI 模型

        Args:
            messages: 对话消息列表（OpenAI 格式）
            tools: OpenAI 格式的工具定义

        Returns:
            LLMResponse: 标准化响应
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools

        response = await self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        # 解析 tool_calls
        raw_tool_calls = choice.message.tool_calls or []
        tool_calls = []
        for tc in raw_tool_calls:
            try:
                arguments = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                arguments = tc.function.arguments
            tool_calls.append({
                "name": tc.function.name,
                "arguments": arguments,
                "id": tc.id,
            })

        return LLMResponse(
            content=choice.message.content,
            tool_calls=tool_calls if tool_calls else None,
        )
