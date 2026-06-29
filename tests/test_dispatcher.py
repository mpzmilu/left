"""
工具调度器单元测试
=================
测试 ToolDispatcher 的各类修复机制和执行链路。
"""

import json
import pytest

from tools.registry import ToolRegistry
from tools.dispatcher import ToolDispatcher


# ============================================================
# 辅助函数
# ============================================================

def sync_echo(**kwargs) -> str:
    """同步回声 handler"""
    return f"ECHO: {kwargs}"


async def async_echo(**kwargs) -> str:
    """异步回声 handler"""
    return f"ECHO: {kwargs}"


async def async_fail(**kwargs) -> str:
    """总是失败的 handler"""
    raise RuntimeError("模拟执行失败")


@pytest.fixture
def registry():
    """准备测试用注册中心"""
    reg = ToolRegistry()
    reg.register(
        name="get_weather",
        handler=async_echo,
        schema={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "units": {"type": "string"},
            },
            "required": ["city"],
        },
        description="获取天气信息",
        is_async=True,
    )
    reg.register(
        name="search_documents",
        handler=async_echo,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
        description="搜索文档",
        is_async=True,
    )
    reg.register(
        name="calculate_sum",
        handler=sync_echo,
        schema={
            "type": "object",
            "properties": {
                "numbers": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["numbers"],
        },
        description="计算总和",
        is_async=False,
    )
    reg.register(
        name="send_email",
        handler=async_echo,
        schema={
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject"],
        },
        description="发送邮件",
        is_async=True,
    )
    reg.register(
        name="execute_code",
        handler=async_echo,
        schema={
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "language": {"type": "string"},
                "timeout": {"type": "integer"},
            },
            "required": ["code"],
        },
        description="执行代码",
        is_async=True,
    )
    return reg


# ============================================================
# 工具名修复测试
# ============================================================

class TestToolNameRepair:
    """工具名模糊匹配修复测试"""

    def test_exact_match(self, registry):
        """精确匹配"""
        dispatcher = ToolDispatcher(registry=registry)
        assert dispatcher._repair_tool_name("get_weather") == "get_weather"
        assert dispatcher._repair_tool_name("search_documents") == "search_documents"

    def test_lowercase_match(self, registry):
        """小写匹配"""
        dispatcher = ToolDispatcher(registry=registry)
        # 注册时是 search_documents
        assert dispatcher._repair_tool_name("Get_Weather") == "get_weather"

    def test_suffix_noise(self, registry):
        """去掉后缀噪音匹配"""
        dispatcher = ToolDispatcher(registry=registry)
        assert dispatcher._repair_tool_name("get_weather_tool") == "get_weather"
        assert dispatcher._repair_tool_name("search_documents_function") == "search_documents"
        assert dispatcher._repair_tool_name("send_email_handler") == "send_email"

    @pytest.mark.parametrize("raw,expected", [
        ("getWeather", "get_weather"),       # camelCase → snake_case
        ("SearchDocuments", "search_documents"),
        ("calculateSum", "calculate_sum"),
        ("sendEmail", "send_email"),
    ])
    def test_camel_case_conversion(self, registry, raw, expected):
        """驼峰 → 下划线转换"""
        dispatcher = ToolDispatcher(registry=registry)
        assert dispatcher._repair_tool_name(raw) == expected

    def test_camel_case_with_suffix(self, registry):
        """驼峰 + 后缀噪音"""
        dispatcher = ToolDispatcher(registry=registry)
        assert dispatcher._repair_tool_name("getWeatherTool") == "get_weather"

    def test_fuzzy_match(self, registry):
        """difflib 模糊匹配"""
        dispatcher = ToolDispatcher(registry=registry)
        # get_weather 和 get_wehater 足够接近 (cutoff=0.6)
        result = dispatcher._repair_tool_name("get_wehater")
        assert result == "get_weather"

    def test_fuzzy_match_typo(self, registry):
        """拼写错误模糊匹配"""
        dispatcher = ToolDispatcher(registry=registry)
        result = dispatcher._repair_tool_name("serch_documents")  # 缺字母
        assert result == "search_documents"

    def test_no_match(self, registry):
        """完全无法匹配应返回 None"""
        dispatcher = ToolDispatcher(registry=registry)
        result = dispatcher._repair_tool_name("completely_different_tool")
        assert result is None

    def test_empty_name(self, registry):
        """空名称返回 None"""
        dispatcher = ToolDispatcher(registry=registry)
        assert dispatcher._repair_tool_name("") is None
        assert dispatcher._repair_tool_name(None) is None  # type: ignore

    def test_suffix_stripping_then_lower(self, registry):
        """去后缀后再小写"""
        # 注册名计算器：test 仅做边界
        dispatcher = ToolDispatcher(registry=registry)
        # execute_code 的各种噪音变体
        assert dispatcher._repair_tool_name("ExecuteCodeTool") == "execute_code"
        assert dispatcher._repair_tool_name("Execute_Code_Fn") == "execute_code"


# ============================================================
# 参数修复测试
# ============================================================

class TestArgumentRepair:
    """工具参数 JSON 修复测试"""

    def test_valid_json_dict(self):
        """合法 dict 直接返回"""
        result = ToolDispatcher.repair_tool_arguments({"city": "北京"})
        assert result == {"city": "北京"}

    def test_valid_json_string(self):
        """合法 JSON 字符串"""
        result = ToolDispatcher.repair_tool_arguments('{"city": "北京"}')
        assert result == {"city": "北京"}

    def test_trailing_comma(self):
        """尾随逗号修复"""
        result = ToolDispatcher.repair_tool_arguments('{"city": "北京",}')
        assert result == {"city": "北京"}

    def test_trailing_comma_nested(self):
        """嵌套尾随逗号修复"""
        result = ToolDispatcher.repair_tool_arguments('{"a": [1, 2,], "b": {"c": 3,}}')
        assert result == {"a": [1, 2], "b": {"c": 3}}

    def test_single_quotes(self):
        """单引号修复"""
        result = ToolDispatcher.repair_tool_arguments("{'city': '北京', 'units': 'metric'}")
        assert result == {"city": "北京", "units": "metric"}

    def test_missing_quotes_on_keys(self):
        """未引号键名修复"""
        result = ToolDispatcher.repair_tool_arguments("{city: \"北京\"}")
        assert result == {"city": "北京"}

    def test_bare_string(self):
        """裸字符串包装"""
        result = ToolDispatcher.repair_tool_arguments("hello world")
        assert result == {"value": "hello world"}

    def test_empty_string(self):
        """空字符串"""
        result = ToolDispatcher.repair_tool_arguments("")
        assert result == {}

    def test_non_string_raw(self):
        """非字符串类型"""
        result = ToolDispatcher.repair_tool_arguments(42)
        assert result == {"value": "42"}

    def test_none_raw(self):
        """None 值"""
        result = ToolDispatcher.repair_tool_arguments(None)  # type: ignore
        assert result == {"value": "None"}

    def test_fixable_json_with_mixed_issues(self):
        """混合问题修复"""
        result = ToolDispatcher.repair_tool_arguments(
            "{'name': 'test', 'count': 3, 'tags': ['a', 'b',]}"
        )
        assert result == {"name": "test", "count": 3, "tags": ["a", "b"]}


# ============================================================
# 嵌套包装归一化测试
# ============================================================

class TestNestedNormalization:
    """嵌套参数包装修复测试"""

    def test_direct_wrapping(self):
        """{key: {key: value}} → {key: value}"""
        schema = {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "timeout": {"type": "integer"},
            },
        }
        args = {"code": {"code": "python"}, "timeout": {"timeout": 30}}
        result = ToolDispatcher._normalize_mcp_arguments(args, schema)
        assert result == {"code": "python", "timeout": 30}

    def test_no_wrapping(self):
        """未嵌套时不变"""
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        args = {"x": "hello"}
        result = ToolDispatcher._normalize_mcp_arguments(args, schema)
        assert result == {"x": "hello"}

    def test_no_schema(self):
        """无 schema 时不变"""
        result = ToolDispatcher._normalize_mcp_arguments({"x": {"x": 1}}, None)
        assert result == {"x": {"x": 1}}

    def test_partial_wrapping(self):
        """部分参数嵌套"""
        schema = {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "language": {"type": "string"},
                "timeout": {"type": "integer"},
            },
        }
        args = {"code": {"code": "python"}, "language": "python3", "timeout": 30}
        result = ToolDispatcher._normalize_mcp_arguments(args, schema)
        assert result == {"code": "python", "language": "python3", "timeout": 30}


# ============================================================
# 完整工具执行测试
# ============================================================

class TestToolExecution:
    """工具完整执行链路测试"""

    @pytest.mark.asyncio
    async def test_execute_exact_match(self, registry):
        """精确匹配执行"""
        dispatcher = ToolDispatcher(registry=registry)
        result = await dispatcher.execute_single_tool_call({
            "name": "get_weather",
            "arguments": {"city": "北京"},
            "id": "call_1",
        })
        assert result["error"] is None
        assert "ECHO" in result["result"]
        assert result["tool_name"] == "get_weather"
        assert result["repaired"] is False

    @pytest.mark.asyncio
    async def test_execute_with_name_repair(self, registry):
        """带名修复的执行"""
        dispatcher = ToolDispatcher(registry=registry)
        result = await dispatcher.execute_single_tool_call({
            "name": "get_weather_tool",  # 需要修复
            "arguments": {"city": "上海"},
            "id": "call_2",
        })
        assert result["error"] is None
        assert result["tool_name"] == "get_weather"
        assert result["original_name"] == "get_weather_tool"
        assert result["repaired"] is True

    @pytest.mark.asyncio
    async def test_execute_with_arg_repair(self, registry):
        """带参数修复的执行"""
        dispatcher = ToolDispatcher(registry=registry)
        # 单引号参数
        result = await dispatcher.execute_single_tool_call({
            "name": "get_weather",
            "arguments": "{'city': '广州', 'units': 'celsius'}",
            "id": "call_3",
        })
        assert result["error"] is None
        assert "广州" in result["result"]

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self, registry):
        """未知工具应返回错误"""
        dispatcher = ToolDispatcher(registry=registry)
        result = await dispatcher.execute_single_tool_call({
            "name": "non_existent_tool",
            "arguments": "{}",
            "id": "call_err",
        })
        assert result["error"] is not None
        assert "未找到工具" in result["error"]

    @pytest.mark.asyncio
    async def test_execute_sync_handler(self, registry):
        """同步 handler 执行"""
        dispatcher = ToolDispatcher(registry=registry)
        result = await dispatcher.execute_single_tool_call({
            "name": "calculate_sum",
            "arguments": {"numbers": [1, 2, 3]},
            "id": "call_4",
        })
        assert result["error"] is None

    @pytest.mark.asyncio
    async def test_execute_handler_exception(self, registry):
        """handler 执行异常"""
        registry.register(
            name="will_fail",
            handler=async_fail,
            is_async=True,
        )
        dispatcher = ToolDispatcher(registry=registry)
        result = await dispatcher.execute_single_tool_call({
            "name": "will_fail",
            "arguments": {},
            "id": "call_fail",
        })
        assert result["error"] is not None
        assert "执行异常" in result["error"]

    @pytest.mark.asyncio
    async def test_batch_execute(self, registry):
        """批量执行"""
        dispatcher = ToolDispatcher(registry=registry)
        messages = [{"role": "user", "content": "hi"}]
        tool_calls = [
            {"name": "get_weather", "arguments": {"city": "北京"}, "id": "c1"},
            {"name": "search_documents", "arguments": {"query": "test"}, "id": "c2"},
        ]
        results = await dispatcher.execute_tool_calls(tool_calls, messages)
        assert len(results) == 2
        assert len(messages) == 3  # user + 2 tool results
        assert messages[1]["role"] == "tool"
        assert messages[2]["role"] == "tool"
        assert messages[1]["tool_call_id"] == "c1"
        assert messages[2]["tool_call_id"] == "c2"


# ============================================================
# 进度回调测试
# ============================================================

class TestProgressCallback:
    """进度预览回调测试"""

    @pytest.mark.asyncio
    async def test_progress_callback_called(self, registry):
        """回调应被触发"""
        callbacks: list[dict] = []

        def cb(data):
            callbacks.append(data)

        dispatcher = ToolDispatcher(registry=registry, progress_callback=cb)
        await dispatcher.execute_single_tool_call({
            "name": "get_weather",
            "arguments": {"city": "北京"},
            "id": "call_1",
        })

        assert len(callbacks) >= 2  # running + done
        assert callbacks[0]["status"] == "running"
        assert callbacks[-1]["status"] in ("done", "error")

    @pytest.mark.asyncio
    async def test_progress_callback_silent_tools(self, registry):
        """SILENT_TOOLS 不应触发回调"""
        callbacks: list[dict] = []

        def cb(data):
            callbacks.append(data)

        registry.register(
            name="delegate_task",
            handler=async_echo,
            is_async=True,
        )

        dispatcher = ToolDispatcher(registry=registry, progress_callback=cb)
        await dispatcher.execute_single_tool_call({
            "name": "delegate_task",
            "arguments": {"task": "do something"},
            "id": "call_silent",
        })

        # delegate_task 在 SILENT_TOOLS 中，不应有回调
        assert len(callbacks) == 0

    @pytest.mark.asyncio
    async def test_progress_callback_error(self, registry):
        """错误状态回调"""
        callbacks: list[dict] = []

        def cb(data):
            callbacks.append(data)

        dispatcher = ToolDispatcher(registry=registry, progress_callback=cb)
        await dispatcher.execute_single_tool_call({
            "name": "non_existent",
            "arguments": {},
            "id": "call_err",
        })

        assert len(callbacks) >= 1
        assert callbacks[-1]["status"] == "error"


# ============================================================
# 预览文本测试
# ============================================================

class TestToolPreview:
    """进度预览文本生成测试"""

    def test_search_preview(self):
        """搜索类工具预览"""
        from tools.dispatcher import ToolDispatcher
        preview = ToolDispatcher._generate_preview_text(
            "search_documents", {"query": "Python教程"}
        )
        assert "搜索" in preview
        assert "Python教程" in preview

    def test_memory_preview(self):
        """记忆类工具预览"""
        preview = ToolDispatcher._generate_preview_text(
            "memory", {"action": "add", "target": "project-info"}
        )
        assert "记忆" in preview

    def test_weather_preview(self):
        """天气类工具预览"""
        preview = ToolDispatcher._generate_preview_text(
            "get_weather", {"location": "北京"}
        )
        assert "天气" in preview
        assert "北京" in preview

    def test_code_preview(self):
        """代码类工具预览"""
        preview = ToolDispatcher._generate_preview_text(
            "execute_code", {"language": "python", "code": "print('hi')"}
        )
        assert "代码" in preview

    def test_delegate_preview(self):
        """委派类工具预览"""
        preview = ToolDispatcher._generate_preview_text(
            "delegate_task", {"task": "搜索并整理结果"}
        )
        assert "委派" in preview

    def test_todo_preview(self):
        """待办类工具预览"""
        preview = ToolDispatcher._generate_preview_text(
            "todo_manager", {"action": "create", "content": "买牛奶"}
        )
        assert "待办" in preview

    def test_generic_preview(self):
        """通用预览"""
        preview = ToolDispatcher._generate_preview_text(
            "custom_tool", {"param1": "value1", "param2": 42}
        )
        assert "custom_tool" in preview
        assert "param1" in preview
