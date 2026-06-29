"""
工具注册中心单元测试
===================
测试 ToolRegistry 的注册、查询、过滤、线程安全等核心功能。
"""

import pytest
import threading

from tools.registry import ToolRegistry, ToolEntry


# ============================================================
# 辅助函数
# ============================================================

def sync_handler(**kwargs):
    """同步测试 handler"""
    return "sync done"


async def async_handler(**kwargs):
    """异步测试 handler"""
    return "async done"


# ============================================================
# 注册 / 注销
# ============================================================

class TestRegister:
    """工具注册测试"""

    def test_register_tool(self):
        """注册一个有效工具"""
        registry = ToolRegistry()
        name = registry.register(
            name="get_weather",
            handler=sync_handler,
            description="获取天气",
        )
        assert name == "get_weather"
        assert registry.count == 1

    def test_register_with_schema(self):
        """注册含参数的工具"""
        registry = ToolRegistry()
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
            },
            "required": ["city"],
        }
        registry.register(
            name="get_weather",
            handler=sync_handler,
            schema=schema,
            description="获取城市天气",
        )
        entry = registry.get_tool("get_weather")
        assert entry is not None
        assert entry.schema == schema
        assert entry.description == "获取城市天气"

    def test_register_duplicate_raises(self):
        """重复注册应抛出异常"""
        registry = ToolRegistry()
        registry.register(name="my_tool", handler=sync_handler)
        with pytest.raises(ValueError, match="已注册"):
            registry.register(name="my_tool", handler=sync_handler)

    def test_register_duplicate_with_overwrite(self):
        """设置 overwrite=True 应覆盖"""
        registry = ToolRegistry()
        registry.register(name="my_tool", handler=sync_handler, description="v1")
        registry.register(name="my_tool", handler=sync_handler, description="v2", overwrite=True)
        entry = registry.get_tool("my_tool")
        assert entry is not None
        assert entry.description == "v2"

    def test_register_empty_name_raises(self):
        """空名称应抛出异常"""
        registry = ToolRegistry()
        with pytest.raises(ValueError, match="不能为空"):
            registry.register(name="", handler=sync_handler)
        with pytest.raises(ValueError, match="不能为空"):
            registry.register(name="   ", handler=sync_handler)

    def test_register_async_flag(self):
        """异步工具标记"""
        registry = ToolRegistry()
        registry.register(name="async_tool", handler=async_handler, is_async=True)
        entry = registry.get_tool("async_tool")
        assert entry is not None
        assert entry.is_async is True

    def test_register_toolset(self):
        """工具集标签"""
        registry = ToolRegistry()
        registry.register(name="search", handler=sync_handler, toolset="search")
        entry = registry.get_tool("search")
        assert entry is not None
        assert entry.toolset == "search"

    def test_unregister(self):
        """注销工具"""
        registry = ToolRegistry()
        registry.register(name="temp", handler=sync_handler)
        assert registry.count == 1

        result = registry.unregister("temp")
        assert result is True
        assert registry.count == 0
        assert registry.get_tool("temp") is None

    def test_unregister_not_found(self):
        """注销不存在的工具返回 False"""
        registry = ToolRegistry()
        result = registry.unregister("non_existent")
        assert result is False

    def test_register_many(self):
        """批量注册"""
        registry = ToolRegistry()
        names = registry.register_many([
            {"name": "a", "handler": sync_handler},
            {"name": "b", "handler": sync_handler, "description": "tool b"},
            {"name": "c", "handler": async_handler, "is_async": True},
        ])
        assert names == ["a", "b", "c"]
        assert registry.count == 3


# ============================================================
# 查询 / 过滤
# ============================================================

class TestQuery:
    """工具查询测试"""

    def test_get_tool_exists(self):
        """查找存在的工具"""
        registry = ToolRegistry()
        registry.register(name="my_tool", handler=sync_handler)
        entry = registry.get_tool("my_tool")
        assert entry is not None
        assert entry.name == "my_tool"

    def test_get_tool_not_exists(self):
        """查找不存在的工具返回 None"""
        registry = ToolRegistry()
        entry = registry.get_tool("non_existent")
        assert entry is None

    def test_has_tool(self):
        """检查工具是否存在"""
        registry = ToolRegistry()
        registry.register(name="exists", handler=sync_handler)
        assert registry.has_tool("exists") is True
        assert registry.has_tool("missing") is False

    def test_list_tools_all(self):
        """列出所有工具"""
        registry = ToolRegistry()
        registry.register(name="a", handler=sync_handler)
        registry.register(name="b", handler=sync_handler)
        tools = registry.list_tools()
        assert len(tools) == 2
        assert {t.name for t in tools} == {"a", "b"}

    def test_list_tools_by_toolset(self):
        """按工具集过滤"""
        registry = ToolRegistry()
        registry.register(name="search", handler=sync_handler, toolset="search")
        registry.register(name="memory", handler=sync_handler, toolset="system")
        registry.register(name="calc", handler=sync_handler, toolset="default")

        search_tools = registry.list_tools(toolset="search")
        assert len(search_tools) == 1
        assert search_tools[0].name == "search"

        system_tools = registry.list_tools(toolset="system")
        assert len(system_tools) == 1

        default_tools = registry.list_tools(toolset="default")
        assert len(default_tools) == 1

    def test_list_openai_tools(self):
        """OpenAI 格式输出"""
        registry = ToolRegistry()
        registry.register(
            name="test",
            handler=sync_handler,
            schema={"type": "object", "properties": {"x": {"type": "string"}}},
            description="测试工具",
        )
        openai_tools = registry.list_openai_tools()
        assert len(openai_tools) == 1
        assert openai_tools[0]["type"] == "function"
        assert openai_tools[0]["function"]["name"] == "test"

    def test_get_toolsets(self):
        """获取所有工具集名称"""
        registry = ToolRegistry()
        registry.register(name="a", handler=sync_handler, toolset="default")
        registry.register(name="b", handler=sync_handler, toolset="search")
        registry.register(name="c", handler=sync_handler, toolset="system")
        toolsets = registry.get_toolsets()
        assert sorted(toolsets) == ["default", "search", "system"]


# ============================================================
# Generation 计数器
# ============================================================

class TestGeneration:
    """Generation 计数器测试"""

    def test_generation_increments_on_register(self):
        """注册应递增 generation"""
        registry = ToolRegistry()
        gen0 = registry.generation
        registry.register(name="t1", handler=sync_handler)
        assert registry.generation == gen0 + 1
        registry.register(name="t2", handler=sync_handler)
        assert registry.generation == gen0 + 2

    def test_generation_increments_on_unregister(self):
        """注销应递增 generation"""
        registry = ToolRegistry()
        registry.register(name="t", handler=sync_handler)
        gen_before = registry.generation
        registry.unregister("t")
        assert registry.generation > gen_before

    def test_generation_increments_on_clear(self):
        """清空应递增 generation"""
        registry = ToolRegistry()
        registry.register(name="t", handler=sync_handler)
        gen_before = registry.generation
        registry.clear()
        assert registry.generation > gen_before


# ============================================================
# 线程安全
# ============================================================

class TestThreadSafety:
    """线程安全测试"""

    def test_concurrent_registrations(self):
        """并发注册不应丢失条目"""
        registry = ToolRegistry()

        def _register(n: int):
            for i in range(20):
                registry.register(
                    name=f"thread_{n}_tool_{i}",
                    handler=sync_handler,
                )

        threads = [
            threading.Thread(target=_register, args=(t,))
            for t in range(10)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert registry.count == 200  # 10 threads × 20 tools each

    def test_concurrent_read_write(self):
        """并发读写不应死锁"""
        registry = ToolRegistry()
        # 先注册一些
        for i in range(50):
            registry.register(name=f"base_{i}", handler=sync_handler)

        results: list[str] = []

        def writer():
            for i in range(30):
                registry.register(
                    name=f"writer_{i}",
                    handler=sync_handler,
                    overwrite=True,
                )

        def reader():
            for _ in range(30):
                tools = registry.list_tools()
                results.append(f"read_{len(tools)}")

        threads = [
            threading.Thread(target=writer),
            threading.Thread(target=reader),
            threading.Thread(target=writer),
            threading.Thread(target=reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert len(results) > 0


# ============================================================
# 工具条目
# ============================================================

class TestToolEntry:
    """ToolEntry 数据结构测试"""

    def test_to_openai_tool(self):
        """转换为 OpenAI 格式"""
        entry = ToolEntry(
            name="my_tool",
            schema={"type": "object", "properties": {"x": {"type": "string"}}},
            handler=sync_handler,
            description="描述",
        )
        result = entry.to_openai_tool()
        assert result["type"] == "function"
        assert result["function"]["name"] == "my_tool"
        assert result["function"]["description"] == "描述"
        assert result["function"]["parameters"]["properties"]["x"]["type"] == "string"

    def test_to_openai_tool_minimal(self):
        """最小配置的 OpenAI 格式"""
        entry = ToolEntry(name="minimal", schema={}, handler=sync_handler)
        result = entry.to_openai_tool()
        assert result["function"]["name"] == "minimal"
        assert result["function"]["description"] == ""
