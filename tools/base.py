"""
工具基类定义
===========
提供 BaseTool 抽象基类，所有工具需继承此类并实现 execute 方法。
Schema/Registry/Handler 三层抽象的基础层。
"""

import logging
from typing import Any, AsyncGenerator

logger = logging.getLogger(__name__)


class BaseTool:
    """
    工具基类

    所有工具需继承此类，定义 name/description/parameters 属性，
    并实现 execute 方法。

    Usage:
        class GetTime(BaseTool):
            name = "get_time"
            description = "获取当前时间"
            parameters = {
                "type": "object",
                "properties": {
                    "format": {"type": "string", "description": "时间格式"}
                },
            }

            async def execute(self, format: str = "%Y-%m-%d") -> str:
                from datetime import datetime
                return datetime.now().strftime(format)
    """

    name: str = ""
    """工具名称，供 LLM 调用的标识符"""

    description: str = ""
    """工具描述，帮助 LLM 理解何时使用此工具"""

    parameters: dict[str, Any] = {}
    """参数 JSON Schema，定义工具接受的参数"""

    def to_openai_tool(self) -> dict[str, Any]:
        """
        将当前工具转换为 OpenAI 函数调用格式

        Returns:
            dict: OpenAI 格式的工具定义
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    async def execute(self, **kwargs: Any) -> str:
        """
        执行工具逻辑

        Args:
            **kwargs: 工具参数，由 LLM 根据 parameters schema 生成

        Returns:
            str: 工具执行结果文本

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError(
            f"工具 '{self.name}' 未实现 execute 方法"
        )

    async def execute_stream(self, **kwargs: Any) -> AsyncGenerator[str, None]:
        """
        流式执行工具逻辑（可选覆盖）

        默认实现：直接 yield execute() 的完整结果。
        支持流式的工具（如 bash）可覆盖此方法逐行/yield 中间结果。

        Args:
            **kwargs: 工具参数

        Yields:
            str: 执行结果的片段
        """
        yield await self.execute(**kwargs)

    def __repr__(self) -> str:
        return f"Tool({self.name})"
