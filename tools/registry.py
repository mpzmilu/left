"""
工具注册中心
===========
Schema/Registry/Handler 三层抽象中的 Registry 层。

核心组件：
- ToolEntry: 工具条目数据结构
- ToolRegistry: 全局注册中心，支持线程安全的注册/查询/过滤

Usage:
    registry = ToolRegistry()
    registry.register(name="get_weather", schema={...}, handler=my_func)
    entry = registry.get_tool("get_weather")
    tools = registry.list_tools(toolset="default")
"""

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 类型别名
# ----------------------------------------------------------------

# 工具处理函数类型（同步或异步）
ToolHandler = Callable[..., Any]
# 权限检查函数类型：接收 tool_name 和 args，返回 bool
PermissionChecker = Callable[[str, dict[str, Any]], bool]


@dataclass
class ToolEntry:
    """
    工具条目数据结构

    包含工具的全部元数据和执行入口。
    注册后不可变（frozen=True 语义，但保留灵活性）。
    """
    name: str
    """工具名称，供 LLM 调用的标识符"""
    schema: dict[str, Any]
    """参数 JSON Schema"""
    handler: ToolHandler
    """工具执行函数（同步或异步）"""
    description: str = ""
    """工具描述"""
    check_fn: PermissionChecker | None = None
    """权限检查函数（可选）"""
    is_async: bool = False
    """是否异步函数"""
    toolset: str = "default"
    """所属工具集标签"""
    generation: int = 0
    """注册时的 generation 快照"""

    def to_openai_tool(self) -> dict[str, Any]:
        """
        转换为 OpenAI 工具格式

        Returns:
            dict: OpenAI 格式的工具定义
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema,
            },
        }


class ToolRegistry:
    """
    工具注册中心

    管理所有可用工具的注册、查询和生命周期。
    线程安全，每次修改操作会递增 generation 计数器。

    非单例模式，推荐通过依赖注入传递实例。
    """

    def __init__(self):
        self._entries: dict[str, ToolEntry] = {}
        self._lock = threading.Lock()
        self._generation: int = 0

    # ----------------------------------------------------------------
    # 属性
    # ----------------------------------------------------------------

    @property
    def generation(self) -> int:
        """
        当前 generation 值

        每次注册/注销时递增，用于缓存失效检测。
        """
        return self._generation

    @property
    def count(self) -> int:
        """已注册工具数量"""
        return len(self._entries)

    # ----------------------------------------------------------------
    # 注册 / 注销
    # ----------------------------------------------------------------

    def register(
        self,
        name: str,
        handler: ToolHandler,
        schema: dict[str, Any] | None = None,
        description: str = "",
        check_fn: PermissionChecker | None = None,
        is_async: bool = False,
        toolset: str = "default",
        overwrite: bool = False,
    ) -> str:
        """
        注册一个工具

        Args:
            name: 工具名称
            handler: 工具处理函数
            schema: 参数 JSON Schema（默认 {type: object, properties: {}}）
            description: 工具描述
            check_fn: 权限检查函数
            is_async: 是否为异步函数
            toolset: 所属工具集
            overwrite: 已存在时是否覆盖

        Returns:
            str: 注册的工具名称

        Raises:
            ValueError: 名称已存在且 overwrite=False 时抛出
        """
        if not name or not name.strip():
            raise ValueError("工具名称不能为空")

        name = name.strip()
        resolved_schema = schema or {"type": "object", "properties": {}}

        with self._lock:
            if name in self._entries and not overwrite:
                raise ValueError(
                    f"工具 '{name}' 已注册（设置 overwrite=True 覆盖）"
                )

            self._generation += 1
            entry = ToolEntry(
                name=name,
                schema=resolved_schema,
                handler=handler,
                description=description,
                check_fn=check_fn,
                is_async=is_async,
                toolset=toolset,
                generation=self._generation,
            )
            self._entries[name] = entry
            logger.debug(
                "注册工具: %s (toolset=%s, async=%s, gen=%d)",
                name, toolset, is_async, self._generation,
            )

        return name

    def unregister(self, name: str) -> bool:
        """
        注销一个工具

        Args:
            name: 工具名称

        Returns:
            bool: 注销成功返回 True，未找到返回 False
        """
        with self._lock:
            if name not in self._entries:
                logger.warning("注销失败: 工具 '%s' 未注册", name)
                return False
            del self._entries[name]
            self._generation += 1
            logger.debug("注销工具: %s (gen=%d)", name, self._generation)
        return True

    def register_from_basetool(
        self,
        tool: Any,
        toolset: str = "default",
        overwrite: bool = False,
    ) -> str:
        """
        从 BaseTool 实例注册

        兼容 tools/base.py 中的 BaseTool 子类。

        Args:
            tool: BaseTool 实例
            toolset: 所属工具集
            overwrite: 已存在时是否覆盖

        Returns:
            str: 注册的工具名称
        """
        return self.register(
            name=tool.name,
            handler=tool.execute,
            schema=tool.parameters,
            description=tool.description,
            is_async=True,  # BaseTool.execute 为 async
            toolset=toolset,
            overwrite=overwrite,
        )

    # ----------------------------------------------------------------
    # 查询
    # ----------------------------------------------------------------

    def get_tool(self, name: str) -> ToolEntry | None:
        """
        按名称查找工具（精确匹配）

        Args:
            name: 工具名称

        Returns:
            ToolEntry | None: 找到的工具条目
        """
        return self._entries.get(name)

    def list_tools(
        self,
        toolset: str | None = None,
    ) -> list[ToolEntry]:
        """
        列出工具列表

        Args:
            toolset: 过滤工具集，None 返回全部

        Returns:
            list[ToolEntry]: 工具条目列表
        """
        if toolset is None:
            return list(self._entries.values())
        return [
            entry for entry in self._entries.values()
            if entry.toolset == toolset
        ]

    def list_openai_tools(
        self,
        toolset: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        列出 OpenAI 格式的工具定义

        Args:
            toolset: 过滤工具集

        Returns:
            list[dict]: OpenAI 工具格式列表
        """
        return [
            entry.to_openai_tool()
            for entry in self.list_tools(toolset=toolset)
        ]

    def has_tool(self, name: str) -> bool:
        """
        检查工具是否已注册

        Args:
            name: 工具名称

        Returns:
            bool: 是否存在
        """
        return name in self._entries

    def get_toolsets(self) -> list[str]:
        """
        获取所有已注册的工具集名称

        Returns:
            list[str]: 工具集名称列表
        """
        toolsets: set[str] = set()
        with self._lock:
            for entry in self._entries.values():
                toolsets.add(entry.toolset)
        return sorted(toolsets)

    # ----------------------------------------------------------------
    # 批量操作
    # ----------------------------------------------------------------

    def clear(self) -> None:
        """清空所有注册"""
        with self._lock:
            self._entries.clear()
            self._generation += 1
            logger.debug("清空注册中心 (gen=%d)", self._generation)

    def register_many(
        self,
        entries: list[dict[str, Any]],
        toolset: str = "default",
    ) -> list[str]:
        """
        批量注册工具

        Args:
            entries: 工具配置列表，每项为 register 的参数字典
            toolset: 默认工具集

        Returns:
            list[str]: 成功注册的工具名称列表
        """
        names: list[str] = []
        for entry_cfg in entries:
            entry_cfg = dict(entry_cfg)
            entry_cfg.setdefault("toolset", toolset)
            name = self.register(**entry_cfg)
            names.append(name)
        return names
