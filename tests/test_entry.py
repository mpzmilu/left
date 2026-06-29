"""
entry.py 单元测试
=============
测试 load_config、BashTool（含注入防护）、FileReadTool/FileWriteTool（含沙箱）。
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


# ================================================================
# 配置测试
# ================================================================

class TestLoadConfig:
    """load_config() 环境变量解析"""

    def test_defaults_without_env(self, monkeypatch):
        """无环境变量时使用默认值"""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("AGENT_CONTEXT_WINDOW", raising=False)
        monkeypatch.delenv("AGENT_MAX_ITERATIONS", raising=False)
        monkeypatch.delenv("AGENT_SHELL_MODE", raising=False)
        monkeypatch.delenv("FILE_SANDBOX_PATH", raising=False)
        monkeypatch.delenv("KNOWLEDGE_STORE", raising=False)
        monkeypatch.delenv("KNOWLEDGE_FILE", raising=False)
        monkeypatch.delenv("MILVUS_HOST", raising=False)
        monkeypatch.delenv("MILVUS_PORT", raising=False)

        from entry import load_config
        cfg = load_config()

        assert cfg["api_key"] == ""
        assert cfg["model"] == "deepseek-v4-flash"
        assert "deepseek" in cfg["base_url"]
        assert cfg["provider"] == "deepseek"
        assert cfg["context_window"] == 65536  # deepseek-v4-flash → 64K
        assert cfg["max_iterations"] == 90
        assert cfg["knowledge_store"] == "file"
        assert cfg["shell_mode"] == "auto"

    def test_provider_openai_auto_config(self, monkeypatch):
        """LLM_PROVIDER=openai 自动设置 base_url 和 model"""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_MODEL", raising=False)

        from entry import load_config
        cfg = load_config()

        assert cfg["provider"] == "openai"
        assert "openai.com" in cfg["base_url"]
        assert cfg["model"] == "gpt-4o"
        assert cfg["context_window"] == 128000  # gpt-4o → 128K

    def test_provider_deepseek_auto_config(self, monkeypatch):
        """LLM_PROVIDER=deepseek 自动设置 base_url 和 model"""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("LLM_PROVIDER", "deepseek")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_MODEL", raising=False)

        from entry import load_config
        cfg = load_config()

        assert cfg["provider"] == "deepseek"
        assert "deepseek" in cfg["base_url"]
        assert cfg["model"] == "deepseek-v4-flash"

    def test_custom_context_window(self, monkeypatch):
        """AGENT_CONTEXT_WINDOW 手动覆盖"""
        monkeypatch.setenv("AGENT_CONTEXT_WINDOW", "32000")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_MODEL", raising=False)

        from entry import load_config
        cfg = load_config()
        assert cfg["context_window"] == 32000

    def test_model_context_map(self):
        """get_context_window 返回正确的窗口大小"""
        from entry import get_context_window
        assert get_context_window("deepseek-v4-flash") == 65536
        assert get_context_window("deepseek-chat") == 65536
        assert get_context_window("gpt-4o") == 128000
        assert get_context_window("gpt-4o-mini") == 128000
        assert get_context_window("claude-opus-4") == 200000
        assert get_context_window("unknown-model") == 4096  # 未知 → 保守值


# ================================================================
# BashTool 测试
# ================================================================

class TestBashTool:
    """BashTool 环境检测和注入防护"""

    def test_resolve_env_windows(self, monkeypatch):
        """auto 模式在 Windows 上返回 windows"""
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delenv("AGENT_SHELL_MODE", raising=False)

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        assert bash._resolved == "windows"
        assert bash._is_unix_like is False

    def test_resolve_env_linux(self, monkeypatch):
        """auto 模式在 Linux 上返回 linux"""
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.delenv("AGENT_SHELL_MODE", raising=False)

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        assert bash._resolved == "linux"
        assert bash._is_unix_like is True

    def test_resolve_env_explicit(self, monkeypatch):
        """显式设置 AGENT_SHELL_MODE"""
        monkeypatch.setenv("AGENT_SHELL_MODE", "wsl")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        assert bash._resolved == "wsl"
        assert bash._is_unix_like is True

    def test_validate_command_blocks_rm_rf(self, monkeypatch):
        """拦截 rm -rf /"""
        monkeypatch.setattr(sys, "platform", "linux")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = bash._validate_command("rm -rf /")
        assert "安全拦截" in result

    def test_validate_command_blocks_mkfs(self, monkeypatch):
        """拦截 mkfs"""
        monkeypatch.setattr(sys, "platform", "linux")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = bash._validate_command("mkfs.ext4 /dev/sda1")
        assert "安全拦截" in result

    def test_validate_command_blocks_fork_bomb(self, monkeypatch):
        """拦截 Fork 炸弹"""
        monkeypatch.setattr(sys, "platform", "linux")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = bash._validate_command(":(){ :|:& };:")
        assert "安全拦截" in result

    def test_validate_command_passes_safe(self, monkeypatch):
        """安全命令通过验证"""
        monkeypatch.setattr(sys, "platform", "linux")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = bash._validate_command("echo hello world")
        assert result == "echo hello world"

    def test_validate_command_passes_apt_install(self, monkeypatch):
        """apt install 通过验证（合法操作）"""
        monkeypatch.setattr(sys, "platform", "linux")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = bash._validate_command("apt install nginx")
        assert result == "apt install nginx"

    def test_validate_command_checks_shlex_syntax(self, monkeypatch):
        """Unix 模式下检测 shell 语法错误"""
        monkeypatch.setattr(sys, "platform", "linux")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = bash._validate_command("echo 'unclosed string")
        assert "安全拦截" in result

    def test_wrap_command_wsl(self, monkeypatch):
        """wsl 模式正确包装命令"""
        monkeypatch.setenv("AGENT_SHELL_MODE", "wsl")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        wrapped = bash._wrap_command("ls -la")
        assert wrapped.startswith("wsl bash -c '")
        assert "ls -la" in wrapped

    def test_wrap_command_windows(self, monkeypatch):
        """windows 模式不包装"""
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delenv("AGENT_SHELL_MODE", raising=False)

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        wrapped = bash._wrap_command("dir")
        assert wrapped == "dir"

    def test_harden_command_windows_skips_linux_fixes(self, monkeypatch):
        """Windows 模式跳过 apt/yum 修复"""
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delenv("AGENT_SHELL_MODE", raising=False)

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = bash._harden_command("apt install nginx")
        assert "DEBIAN_FRONTEND" not in result

    def test_harden_command_linux_adds_y(self, monkeypatch):
        """Linux 模式 apt install 加 -y"""
        monkeypatch.setattr(sys, "platform", "linux")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = bash._harden_command("apt install nginx")
        assert "DEBIAN_FRONTEND" in result
        assert "-y" in result

    @pytest.mark.asyncio
    async def test_execute_blocks_dangerous_command(self, monkeypatch):
        """execute() 拦截危险命令，返回安全提示而非执行"""
        monkeypatch.setattr(sys, "platform", "linux")

        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        result = await bash.execute("rm -rf /")
        assert "安全拦截" in result

    def test_smart_truncate_short(self):
        """短文本不截断"""
        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        text = "hello " * 100
        result = bash._smart_truncate(text, "", limit=8000)
        assert result == text

    def test_smart_truncate_long(self):
        """长文本截断保留头尾"""
        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        text = "ABCDEFGHIJ" * 1000  # 10000 chars
        result = bash._smart_truncate(text, "", limit=100)
        assert len(result) < len(text)
        assert "ABCDEFGHIJ" in result
        assert "...（" in result


# ================================================================
# 文件沙箱测试
# ================================================================

class TestFileSandbox:
    """FileReadTool / FileWriteTool 路径沙箱"""

    @pytest.mark.asyncio
    async def test_read_within_sandbox(self, tmp_path):
        """读取沙箱内的文件允许"""
        config = {"file_sandbox": str(tmp_path)}
        from entry import create_default_tools
        tools = create_default_tools(config)
        read_tool = tools[1]  # FileReadTool

        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world", encoding="utf-8")

        result = await read_tool.execute(str(test_file))
        assert result == "hello world"

    @pytest.mark.asyncio
    async def test_read_outside_sandbox(self, tmp_path):
        """读取沙箱外的文件拒绝"""
        config = {"file_sandbox": str(tmp_path)}
        from entry import create_default_tools
        tools = create_default_tools(config)
        read_tool = tools[1]

        outside = tmp_path.parent / "outside.txt"
        outside.write_text("secret", encoding="utf-8")

        result = await read_tool.execute(str(outside))
        assert "路径越权" in result or "禁止" in result

    @pytest.mark.asyncio
    async def test_read_with_path_traversal(self, tmp_path):
        """相对路径 ../ 穿越被拦截"""
        config = {"file_sandbox": str(tmp_path)}
        from entry import create_default_tools
        tools = create_default_tools(config)
        read_tool = tools[1]

        result = await read_tool.execute("../outside.txt")
        assert "路径越权" in result

    @pytest.mark.asyncio
    async def test_write_system_file_blocked(self, tmp_path):
        """禁止写系统文件（.env）"""
        config = {"file_sandbox": str(tmp_path)}
        from entry import create_default_tools
        tools = create_default_tools(config)
        write_tool = tools[2]  # FileWriteTool

        result = await write_tool.execute(".env", "malicious")
        assert "禁止修改系统文件" in result or "禁止" in result

    @pytest.mark.asyncio
    async def test_write_system_file_blocked_deep(self, tmp_path):
        """禁止写系统文件（knowledge_store.json 即使在子目录）"""
        config = {"file_sandbox": str(tmp_path)}
        from entry import create_default_tools
        tools = create_default_tools(config)
        write_tool = tools[2]

        result = await write_tool.execute(os.path.join("subdir", "knowledge_store.json"), "data")
        assert "禁止修改系统文件" in result or "禁止" in result

    @pytest.mark.asyncio
    async def test_write_within_sandbox(self, tmp_path):
        """写沙箱内文件允许"""
        config = {"file_sandbox": str(tmp_path)}
        from entry import create_default_tools
        tools = create_default_tools(config)
        write_tool = tools[2]

        result = await write_tool.execute("new_file.txt", "hello")
        assert "已写入" in result
        assert (tmp_path / "new_file.txt").read_text() == "hello"

    @pytest.mark.asyncio
    async def test_write_outside_sandbox(self, tmp_path):
        """写沙箱外文件拒绝"""
        config = {"file_sandbox": str(tmp_path)}
        from entry import create_default_tools
        tools = create_default_tools(config)
        write_tool = tools[2]

        result = await write_tool.execute("../outside.txt", "data")
        assert "路径越权" in result

    @pytest.mark.asyncio
    async def test_file_not_found(self, tmp_path):
        """读取不存在的文件返回友好提示"""
        config = {"file_sandbox": str(tmp_path)}
        from entry import create_default_tools
        tools = create_default_tools(config)
        read_tool = tools[1]

        result = await read_tool.execute("nonexistent.txt")
        assert "不存在" in result or "读取失败" in result


# ================================================================
# 工具列表验证
# ================================================================

class TestDefaultTools:
    """create_default_tools 返回值验证"""

    def test_returns_three_tools(self):
        """返回 3 个工具"""
        from entry import create_default_tools
        tools = create_default_tools()
        assert len(tools) == 3

    def test_tool_names(self):
        """工具名称正确"""
        from entry import create_default_tools
        tools = create_default_tools()
        assert [t.name for t in tools] == ["bash", "file_read", "file_write"]

    def test_bash_tool_params(self):
        """BashTool 参数 schema"""
        from entry import create_default_tools
        tools = create_default_tools()
        bash = tools[0]
        assert "command" in bash.parameters["required"]
        assert bash.parameters["properties"]["command"]["type"] == "string"

    def test_file_tool_params(self):
        """FileReadTool / FileWriteTool 参数 schema"""
        from entry import create_default_tools
        tools = create_default_tools()
        read_tool, write_tool = tools[1], tools[2]

        assert "path" in read_tool.parameters["required"]
        assert "path" in write_tool.parameters["required"]
        assert "content" in write_tool.parameters["required"]
