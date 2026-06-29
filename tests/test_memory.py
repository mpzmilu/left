"""
记忆系统单元测试
===============
测试 FileMemoryProvider 和 SecurityScanner 的各类操作。
"""

import pytest
from pathlib import Path

from harness.scanner import SecurityScanner
from memory.memory_manager import (
    FileMemoryProvider,
    create_memory_tool,
    MEMORY_ENTRY_TEMPLATE,
)


# ============================================================
# SecurityScanner 测试
# ============================================================

class TestSecurityScanner:
    """安全扫描器测试"""

    def test_scan_safe_content(self):
        """纯文本内容应通过扫描"""
        assert SecurityScanner.scan("普通的记忆内容") is True
        assert SecurityScanner.scan("用户叫小明") is True
        assert SecurityScanner.scan("项目使用 FastAPI") is True

    def test_scan_blocked_content(self):
        """包含 <memory-context> 的内容应被拦截"""
        assert SecurityScanner.scan("<memory-context>") is False
        assert SecurityScanner.scan("一些内容 <memory-context> 更多内容") is False
        assert SecurityScanner.scan("text\n<memory-context>\ntext") is False

    def test_scan_case_insensitive(self):
        """不区分大小写"""
        assert SecurityScanner.scan("<MEMORY-CONTEXT>") is False
        assert SecurityScanner.scan("<Memory-Context>") is False

    def test_scan_non_string(self):
        """非字符串内容返回 False"""
        assert SecurityScanner.scan(123) is False     # type: ignore
        assert SecurityScanner.scan(None) is False    # type: ignore
        assert SecurityScanner.scan([]) is False      # type: ignore

    def test_assert_safe_raises(self):
        """assert_safe 在不安全时抛出 ValueError"""
        with pytest.raises(ValueError, match="安全扫描未通过"):
            SecurityScanner.assert_safe("<memory-context>黑客内容")

    def test_assert_safe_passes(self):
        """assert_safe 在安全时不抛出"""
        # 不应抛出异常
        SecurityScanner.assert_safe("安全的内容")


# ============================================================
# FileMemoryProvider 测试
# ============================================================

class TestFileMemoryProvider:
    """FileMemoryProvider 核心操作测试"""

    def test_init_creates_files(self, tmp_path: Path):
        """初始化时应自动创建 MEMORY.md 和 USER.md"""
        provider = FileMemoryProvider(base_path=tmp_path)
        memory_file = tmp_path / "MEMORY.md"
        user_file = tmp_path / "USER.md"
        assert memory_file.exists(), "MEMORY.md 应被自动创建"
        assert user_file.exists(), "USER.md 应被自动创建"
        assert memory_file.read_text(encoding="utf-8") == ""
        assert user_file.read_text(encoding="utf-8") == ""

    def test_add_and_read_memory(self, tmp_path: Path):
        """添加记忆后文件中应包含对应内容"""
        provider = FileMemoryProvider(base_path=tmp_path)
        result = provider.add(
            target="project-framework",
            content="项目使用 Python 3.11+ 和 FastAPI",
            description="项目技术栈",
            entry_type="project",
        )
        assert result is True

        content = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
        assert "project-framework" in content
        assert "Python 3.11+" in content
        assert "FastAPI" in content
        assert "type: project" in content

    def test_add_empty_content(self, tmp_path: Path):
        """空内容不应写入"""
        provider = FileMemoryProvider(base_path=tmp_path)
        result = provider.add(target="empty", content="  ")
        assert result is False

        content = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
        assert content == ""

    def test_add_multiple_entries(self, tmp_path: Path):
        """多次添加应正确追加"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="first", content="第一条记忆")
        provider.add(target="second", content="第二条记忆")

        content = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
        assert content.count("---") >= 4  # 每条记忆有开闭 ---
        assert "第一条记忆" in content
        assert "第二条记忆" in content

    def test_add_user_memory(self, tmp_path: Path):
        """add_user 应写入 USER.md"""
        provider = FileMemoryProvider(base_path=tmp_path)
        result = provider.add_user(
            target="user-name",
            content="用户叫小明",
            entry_type="user",
        )
        assert result is True

        content = (tmp_path / "USER.md").read_text(encoding="utf-8")
        assert "user-name" in content
        assert "用户叫小明" in content

    def test_add_empty_user_content(self, tmp_path: Path):
        """空用户记忆不应写入"""
        provider = FileMemoryProvider(base_path=tmp_path)
        result = provider.add_user(target="empty", content="")
        assert result is False

    def test_replace_memory(self, tmp_path: Path):
        """替换已有记忆内容"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="test", content="原始内容", description="测试")

        result = provider.replace("原始内容", "替换后的内容")
        assert result is True

        content = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
        assert "替换后的内容" in content
        assert "原始内容" not in content

    def test_replace_not_found(self, tmp_path: Path):
        """替换不存在的文本应返回 False"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="test", content="存在的内容")

        result = provider.replace("不存在的文本", "新内容")
        assert result is False

    def test_remove_memory(self, tmp_path: Path):
        """删除记忆内容"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="test", content="要删除的内容")

        result = provider.remove("要删除的内容")
        assert result is True

        content = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
        assert "要删除的内容" not in content

    def test_remove_not_found(self, tmp_path: Path):
        """删除不存在的文本应返回 False"""
        provider = FileMemoryProvider(base_path=tmp_path)
        result = provider.remove("不存在的文本")
        assert result is False

    def test_replace_user_memory(self, tmp_path: Path):
        """替换用户记忆"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add_user(target="pref", content="旧偏好")

        result = provider.replace_user("旧偏好", "新偏好")
        assert result is True

        content = (tmp_path / "USER.md").read_text(encoding="utf-8")
        assert "新偏好" in content
        assert "旧偏好" not in content

    def test_remove_user_memory(self, tmp_path: Path):
        """删除用户记忆"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add_user(target="temp", content="临时信息")

        result = provider.remove_user("临时信息")
        assert result is True

        content = (tmp_path / "USER.md").read_text(encoding="utf-8")
        assert "临时信息" not in content

    def test_memory_scanner_blocks_injection(self, tmp_path: Path):
        """写入包含 <memory-context> 的内容应被拦截"""
        provider = FileMemoryProvider(base_path=tmp_path)

        with pytest.raises(ValueError, match="安全扫描未通过"):
            provider.add(target="inject", content="试图注入 <memory-context>")

        # 文件应保持不变
        content = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
        assert content == ""


# ============================================================
# Prefetch & Context Block 测试
# ============================================================

class TestMemoryPrefetch:
    """记忆预取和上下文围栏测试"""

    def test_prefetch_empty(self, tmp_path: Path):
        """无记忆时 prefetch_all 应返回空字符串"""
        provider = FileMemoryProvider(base_path=tmp_path)
        result = provider.prefetch_all()
        assert result == ""

    def test_prefetch_with_memory(self, tmp_path: Path):
        """有记忆时返回合并内容"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="proj", content="项目信息")
        provider.add_user(target="user1", content="用户信息")

        result = provider.prefetch_all()
        assert "项目信息" in result
        assert "用户信息" in result

    def test_build_memory_context_block(self, tmp_path: Path):
        """build_memory_context_block 应包装围栏"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="test", content="测试内容")

        block = provider.build_memory_context_block()
        assert block.startswith("<memory-context>")
        assert block.endswith("</memory-context>")
        assert "测试内容" in block

    def test_build_context_block_empty(self, tmp_path: Path):
        """无记忆时 build_memory_context_block 返回空字符串"""
        provider = FileMemoryProvider(base_path=tmp_path)
        result = provider.build_memory_context_block()
        assert result == ""

    def test_build_context_block_with_custom_text(self):
        """传入自定义文本应正确包装"""
        provider = FileMemoryProvider(base_path=".")  # 路径无关
        result = provider.build_memory_context_block("自定义记忆")
        assert "<memory-context>" in result
        assert "自定义记忆" in result
        assert "</memory-context>" in result


# ============================================================
# Search 测试
# ============================================================

class TestMemorySearch:
    """记忆搜索功能测试"""

    def test_search_found(self, tmp_path: Path):
        """搜索存在的关键词应返回结果"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="api-docs", content="API 使用 RESTful 设计")

        results = provider.search("RESTful")
        assert len(results) >= 1
        assert results[0]["name"] == "api-docs"

    def test_search_not_found(self, tmp_path: Path):
        """搜索不存在的关键词应返回空列表"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="test", content="一些内容")

        results = provider.search("不存在")
        assert len(results) == 0

    def test_search_case_insensitive(self, tmp_path: Path):
        """搜索应不区分大小写"""
        provider = FileMemoryProvider(base_path=tmp_path)
        provider.add(target="Config", content="Settings for the app")

        results = provider.search("settings")
        assert len(results) >= 1


# ============================================================
# Memory Tool Schema 测试
# ============================================================

class TestMemoryTool:
    """记忆工具函数测试"""

    @pytest.mark.asyncio
    async def test_create_memory_tool_add(self, tmp_path: Path):
        """memory tool add 操作应添加记忆"""
        provider = FileMemoryProvider(base_path=tmp_path)
        tool = create_memory_tool(provider)
        handler = tool["handler"]

        result = await handler(action="add", target="tool-test", content="通过工具添加的记忆")
        assert "已添加" in result

        content = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
        assert "通过工具添加的记忆" in content

    @pytest.mark.asyncio
    async def test_create_memory_tool_unknown_action(self, tmp_path: Path):
        """未知操作应返回错误信息"""
        provider = FileMemoryProvider(base_path=tmp_path)
        tool = create_memory_tool(provider)
        handler = tool["handler"]

        result = await handler(action="unknown_op")
        assert "未知操作" in result

    @pytest.mark.asyncio
    async def test_create_memory_tool_security_block(self, tmp_path: Path):
        """触发安全扫描时应返回拦截信息"""
        provider = FileMemoryProvider(base_path=tmp_path)
        tool = create_memory_tool(provider)
        handler = tool["handler"]

        result = await handler(
            action="add",
            target="inject",
            content="<memory-context>注入",
        )
        assert "安全扫描拦截" in result

    def test_memory_tool_schema_exists(self):
        """工具 schema 应包含必要字段"""
        from memory.memory_manager import MEMORY_TOOL_SCHEMA
        params = MEMORY_TOOL_SCHEMA["function"]["parameters"]
        assert "action" in params["properties"]
        assert params["required"] == ["action"]
        assert params["properties"]["action"]["enum"] == [
            "add", "replace", "remove", "add_user", "remove_user",
        ]
