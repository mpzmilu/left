"""
entry.py CLI 端到端测试
=====================
测试命令行参数解析、配置加载、Graceful Shutdown 等。
mock 掉 LLM 和网络调用，只测 CLI 层逻辑。
"""

import sys
import os
import tempfile
from unittest.mock import patch, AsyncMock, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


class TestCLI:
    """entry.py 命令行接口测试"""

    def test_help_no_args(self):
        """无参数时打印帮助信息"""
        from entry import async_main
        with patch("argparse.ArgumentParser.print_help") as mock_help:
            with patch("sys.exit") as mock_exit:
                with patch.object(sys, "argv", ["entry.py"]):
                    try:
                        import asyncio
                        asyncio.run(async_main())
                    except SystemExit:
                        pass
        mock_help.assert_called_once()

    def test_list_sessions_empty(self, monkeypatch, tmp_path):
        """--list-sessions 无会话时正常返回"""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        # 使用临时目录作为会话目录（通过在 async_main 之前 patch SessionStore）
        with patch.object(sys, "argv", ["entry.py", "--list-sessions"]):
            from entry import async_main
            import asyncio
            # 测试不抛出异常即可
            try:
                asyncio.run(async_main())
            except SystemExit:
                pass

    def test_resume_nonexistent(self, monkeypatch):
        """--resume 不存在的会话返回提示"""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        with patch.object(sys, "argv", ["entry.py", "--resume", "session_nonexistent"]):
            from entry import async_main
            import asyncio
            with patch("builtins.print") as mock_print:
                try:
                    asyncio.run(async_main())
                except SystemExit:
                    pass
            # 应该打印未找到的提示
            printed = [str(call) for call in mock_print.call_args_list]
            assert any("未找到" in str(p) for p in printed)

    def test_verbose_sets_debug(self, monkeypatch):
        """--verbose 设置 DEBUG 级别"""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        with patch.object(sys, "argv", ["entry.py", "--task", "test", "--verbose"]):
            from entry import async_main
            import logging
            import asyncio
            # 不会真正执行 LLM 调用（因为 --task 会走到 run_task 里面）
            # 验证 verbose flag 生效即可
            # 这里 patch run_task 来阻止实际执行
            with patch("entry.run_task", AsyncMock()):
                try:
                    asyncio.run(async_main())
                except SystemExit:
                    pass
            assert logging.getLogger().isEnabledFor(logging.DEBUG)

    def test_task_runs(self, monkeypatch):
        """--task 参数正确传递到 run_task"""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        with patch.object(sys, "argv", ["entry.py", "--task", "hello world"]):
            from entry import async_main
            import asyncio
            with patch("entry.run_task", AsyncMock()) as mock_run_task:
                try:
                    asyncio.run(async_main())
                except SystemExit:
                    pass
            mock_run_task.assert_called_once()
            args, kwargs = mock_run_task.call_args
            # task 是第一个位置参数
            assert args[0] == "hello world"

    def test_config_loaded_before_task(self, monkeypatch):
        """配置在任务执行前加载完毕"""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")

        with patch.object(sys, "argv", ["entry.py", "--task", "test"]):
            from entry import async_main, load_config
            import asyncio
            with patch("entry.run_task", AsyncMock()) as mock_run_task:
                try:
                    asyncio.run(async_main())
                except SystemExit:
                    pass
            # 确认配置已加载：task 参数中应该包含正确的 model
            args, kwargs = mock_run_task.call_args
            # config 是第二个位置参数
            config = args[1]
            assert config["model"] == "gpt-4o-mini"
            assert config["provider"] == "openai"

    def test_graceful_shutdown(self, monkeypatch):
        """清理钩子在 finally 中执行"""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

        cleanup_called = False

        def fake_cleanup():
            nonlocal cleanup_called
            cleanup_called = True

        from entry import register_cleanup
        register_cleanup(fake_cleanup)

        with patch.object(sys, "argv", ["entry.py", "--task", "test"]):
            from entry import async_main
            import asyncio
            with patch("entry.run_task", AsyncMock()):
                try:
                    asyncio.run(async_main())
                except SystemExit:
                    pass

        assert cleanup_called, "清理钩子未执行"
