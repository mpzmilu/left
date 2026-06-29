"""
Agent 入口脚本
============
两种运行模式：
  python entry.py --task "部署 MySQL"    单次任务
  python entry.py --interactive           交互对话

环境变量：
  OPENAI_API_KEY      API 密钥（必填）
  OPENAI_BASE_URL     API 地址（默认 https://api.deepseek.com/v1，兼容 OpenAI 格式）
  OPENAI_MODEL        模型名（默认 deepseek-v4-flash）
  LLM_PROVIDER        LLM 提供商: deepseek / openai / custom（自动设置 base_url 和 model）

  KNOWLEDGE_STORE     知识存储: memory / file / milvus（默认 file）
  KNOWLEDGE_FILE      文件存储路径（默认 knowledge_store.json）
  MILVUS_HOST         Milvus 地址（默认 localhost）
  MILVUS_PORT         Milvus 端口（默认 19530）

  AGENT_SHELL_MODE    Shell 环境: auto / windows / linux / wsl / gitbash（默认 auto）
  AGENT_MAX_ITERATIONS 最大迭代次数（默认 90）
  AGENT_CONTEXT_WINDOW 上下文窗口大小（留空自动根据模型选择）
  MAX_SESSIONS         最大保留会话数（默认 50）
  FILE_SANDBOX_PATH    文件读写沙箱目录（默认项目根目录）

  LOG_FORMAT           日志格式: text / json（默认 text）
  LOG_LEVEL            日志级别: DEBUG / INFO / WARNING / ERROR（默认 INFO）

支持模型上下文窗口自动适配：
  deepseek-chat / deepseek-reasoner → 64K
  gpt-4o / gpt-4o-mini → 128K
  claude-3-opus / claude-3-sonnet / claude-3-haiku → 200K
  其他 → 4096（保守值，防止未知模型超限）
  设置 AGENT_CONTEXT_WINDOW 环境变量可手动覆盖
"""

import argparse
import asyncio
import inspect
import json
import logging
import os
import re
import signal
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 结构化日志（根据 LOG_FORMAT 切换 text/json，兼容 logging.basicConfig）
try:
    from harness.logging import setup_logging, get_logger
    setup_logging()
except ImportError:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

logger = logging.getLogger("entry")

# ---- 压制干扰性日志（httpx 请求行、模块 INFO 等） ----

_NOISY_LOGGERS = [
    "httpx",
    "httpx._client",
    "httpx._transport",
    "httpcore",
    "httpcore._async",
    "agent.reflection",
    "tools.dispatcher",
    "tools.registry",
    "knowledge.store",
    "knowledge.embedding",
    "knowledge.bridge",
    "knowledge.extractor",
    "memory.memory_manager",
]


def _suppress_noisy_loggers() -> None:
    """将干扰性日志模块升到 WARNING 级别（仅压制 INFO）"""
    for name in _NOISY_LOGGERS:
        mod_logger = logging.getLogger(name)
        if mod_logger.level <= logging.INFO and not mod_logger.handlers:
            mod_logger.setLevel(logging.WARNING)

# ---- 模型上下文窗口映射 ----
MODEL_CONTEXT_MAP: dict[str, int] = {
    "deepseek-v4-flash": 65536,
    "deepseek-chat": 65536,
    "deepseek-reasoner": 65536,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-4-turbo": 128000,
    "gpt-4": 8192,
    "gpt-3.5-turbo": 16385,
    "claude-3-opus-20240229": 200000,
    "claude-3-sonnet-20240229": 200000,
    "claude-3-haiku-20240307": 200000,
    "claude-opus-4": 200000,
    "claude-sonnet-4": 200000,
}

# ---- 提供商默认配置 ----
PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-v4-flash",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o",
    },
    "custom": {
        "base_url": "",
        "model": "",
    },
}

# ---- 危险的 Shell 命令模式 ----
DESTRUCTIVE_SHELL_PATTERNS: list[tuple[str, str]] = [
    (r'\brm\s+-rf\s+[/~](?:\s|$)', "递归删除根目录/家目录"),
    (r'\bdd\s+if=.*\s+of=', "磁盘直接写入 (dd)"),
    (r'\bmkfs\.\w+', "格式化磁盘 (mkfs)"),
    (r'\bmkswap\b', "格式化交换分区"),
    (r'\bfdisk\b.*/dev/', "磁盘分区操作"),
    (r':\s*\(\s*\)\s*\{', "Fork 炸弹"),
    (r'\bchmod\s+777\s+/', "修改根目录权限为 777"),
    (r'\bchown\s+\w+\s+/', "修改根目录所有者"),
    (r'(?:\s|&&|\||;|^)>\s*/dev/(?!null\b)', "直接写入设备文件（排除 > /dev/null）"),
]


# ----------------------------------------------------------------
# 配置
# ----------------------------------------------------------------

def get_context_window(model: str) -> int:
    """根据模型名获取上下文窗口大小"""
    for key, size in MODEL_CONTEXT_MAP.items():
        if key in model or model in key:
            return size
    return 4096  # 默认保守值，防止超出未注册模型的上下文限制


def load_config() -> dict:
    """从环境变量加载配置（含 .env 文件自动加载）"""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    api_key = os.environ.get("OPENAI_API_KEY", "")
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    model = os.environ.get("OPENAI_MODEL", "")

    # 提供商自动配置
    if provider and provider in PROVIDER_DEFAULTS:
        defaults = PROVIDER_DEFAULTS[provider]
        if not base_url:
            base_url = defaults["base_url"]
        if not model:
            model = defaults["model"]
    else:
        if not base_url:
            base_url = "https://api.deepseek.com/v1"
        if not model:
            model = "deepseek-v4-flash"

    # 上下文窗口
    context_window_str = os.environ.get("AGENT_CONTEXT_WINDOW", "")
    context_window = int(context_window_str) if context_window_str else get_context_window(model)

    cfg = {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "provider": provider or ("deepseek" if "deepseek" in base_url else "openai" if "openai" in base_url else "custom"),
        "context_window": context_window,
        "max_iterations": int(os.environ.get("AGENT_MAX_ITERATIONS", "90")),
        "knowledge_store": os.environ.get("KNOWLEDGE_STORE", "file"),
        "knowledge_file": os.environ.get("KNOWLEDGE_FILE", "knowledge_store.json"),
        "milvus_host": os.environ.get("MILVUS_HOST", "localhost"),
        "milvus_port": int(os.environ.get("MILVUS_PORT", "19530")),
        "shell_mode": os.environ.get("AGENT_SHELL_MODE", "auto"),
        "file_sandbox": os.environ.get("FILE_SANDBOX_PATH", ""),
    }

    # 启动校验
    if not cfg["api_key"]:
        logger.warning("未设置 OPENAI_API_KEY，LLM 调用会失败")
    if cfg["provider"] != "deepseek" and "deepseek" in cfg["base_url"]:
        logger.warning("提供商(%s) 与 base_url(%s) 可能不匹配", cfg["provider"], cfg["base_url"])
    if cfg["provider"] == "deepseek" and "openai.com" in cfg["base_url"]:
        logger.warning("提供商(deepseek) 与 base_url(%s) 可能不匹配", cfg["base_url"])

    logger.info("配置: 模型=%s 提供商=%s 上下文=%d base_url=%s",
                cfg["model"], cfg["provider"], cfg["context_window"], cfg["base_url"])

    return cfg


# ----------------------------------------------------------------
# 工具定义
# ----------------------------------------------------------------

def create_default_tools(config: dict | None = None) -> list:
    """
    创建 Agent 基础工具集

    包含：
    - bash:   Shell 命令执行（含注入防护）
    - file_read:  读取文件（沙箱限制）
    - file_write: 写入文件（沙箱限制）
    """
    config = config or {}
    from tools.base import BaseTool

    # ---- 沙箱目录 ----
    _sandbox = config.get("file_sandbox") or os.getcwd()

    def _resolve_safe_path(path: str, allow_write: bool = False) -> str:
        """
        解析并验证路径是否在沙箱内

        Args:
            path: 用户请求的路径
            allow_write: 写操作额外禁止系统文件

        Returns:
            str: 安全解析后的绝对路径

        Raises:
            ValueError: 路径越权或禁止访问
        """
        base = Path(_sandbox).resolve()
        target = (base / path).resolve()

        # 检查是否在沙箱内
        try:
            target.relative_to(base)
        except ValueError:
            raise ValueError(
                f"路径越权: {path}\n"
                f"  沙箱目录: {_sandbox}\n"
                f"  不允许访问沙箱外的文件"
            )

        # 写操作：禁止覆盖系统文件
        if allow_write:
            blocked_files = {
                ".env", ".env.example", "MEMORY.md", "USER.md",
                "knowledge_store.json", ".dockerignore", "Dockerfile",
            }
            if target.name in blocked_files:
                raise ValueError(f"禁止修改系统文件: {target.name}")

        return str(target)

    class BashTool(BaseTool):
        """执行 Shell 命令（自动适配 Windows/Linux 环境）

        通过 AGENT_SHELL_MODE 环境变量控制运行模式：
          auto     （默认）自动检测：Windows→cmd.exe，其他→bash
          windows  强制 Windows cmd.exe
          linux    强制 Linux bash
          wsl      通过 wsl bash -c 转发命令
          gitbash  通过 Git Bash 执行
        """
        name = "bash"
        description = "执行 Shell 命令，自动适配 Windows/Linux 环境。设置 AGENT_SHELL_MODE=wsl 可经 WSL 执行 Linux 命令。"
        parameters = {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "要执行的 Shell 命令",
                },
                "timeout": {
                    "type": "integer",
                    "description": "超时秒数（默认 60）",
                },
            },
            "required": ["command"],
        }

        def __init__(self):
            self._shell_mode = os.environ.get("AGENT_SHELL_MODE", "auto")
            self._resolved = self._resolve_env()

        def _resolve_env(self) -> str:
            """解析最终运行模式"""
            mode = self._shell_mode
            if mode != "auto":
                return mode
            # 自动检测：Windows → windows，其余 → linux
            if sys.platform == "win32":
                return "windows"
            return "linux"

        @property
        def _is_unix_like(self) -> bool:
            """当前是否类 Unix 环境（linux/wsl/gitbash）"""
            return self._resolved in ("linux", "wsl", "gitbash")

        def _wrap_command(self, cmd: str) -> str:
            """
            根据环境包装命令：
            - windows: 直接执行（cmd.exe）
            - linux:   直接执行（bash）
            - wsl:     通过 wsl bash -c 转发
            - gitbash: 通过 Git Bash 执行
            """
            if self._resolved == "wsl":
                escaped = cmd.replace("'", "'\\''")
                return f"wsl bash -c '{escaped}'"
            elif self._resolved == "gitbash":
                escaped = cmd.replace("'", "'\\''")
                # 常见 Git Bash 安装路径
                for bp in [
                    "C:\\Program Files\\Git\\bin\\bash.exe",
                    "C:\\Program Files (x86)\\Git\\bin\\bash.exe",
                ]:
                    if os.path.exists(bp):
                        return f'"{bp}" -c \'{escaped}\''
                # 未找到 Git Bash，退回到 cmd
                return cmd
            return cmd

        async def execute(self, command: str, timeout: int = 60) -> str:
            safe_cmd = self._harden_command(command)
            safe_cmd = self._validate_command(safe_cmd)
            # 如果验证拦截了命令（返回 echo 安全提示），直接返回，不执行子进程
            if safe_cmd.startswith("echo '安全拦截") or safe_cmd.startswith('echo "安全拦截'):
                return safe_cmd
            safe_cmd = self._wrap_command(safe_cmd)
            try:
                proc = await asyncio.create_subprocess_shell(
                    safe_cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(), timeout=timeout
                    )
                except asyncio.TimeoutError:
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass
                    return f"命令超时（{timeout}s），如需更长时间请设置 timeout 参数"

                stdout_str = stdout.decode("utf-8", errors="replace") if stdout else ""
                stderr_str = stderr.decode("utf-8", errors="replace") if stderr else ""
                output = self._smart_truncate(stdout_str, stderr_str)
                if proc.returncode != 0 and not output:
                    output = f"命令退出码 {proc.returncode}，无输出"
                return output
            except Exception as e:
                return f"命令执行失败: {e}"

        async def execute_stream(self, command: str, timeout: int = 60):
            """流式执行 Shell 命令，逐行 yield 输出"""
            import asyncio
            safe_cmd = self._harden_command(command)
            safe_cmd = self._validate_command(safe_cmd)
            safe_cmd = self._wrap_command(safe_cmd)
            try:
                proc = await asyncio.create_subprocess_shell(
                    safe_cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )

                stdout_task = asyncio.create_task(
                    self._collect_stream(proc.stdout)
                )
                stderr_task = asyncio.create_task(
                    self._collect_stream(proc.stderr, "[stderr] ")
                )

                done, pending = await asyncio.wait(
                    [stdout_task, stderr_task],
                    timeout=timeout,
                )

                if pending:
                    proc.kill()
                    for task in pending:
                        task.cancel()
                    yield f"\n命令超时（{timeout}s）\n"

                for task in done:
                    for chunk in task.result():
                        if chunk.strip():
                            yield chunk

            except asyncio.TimeoutError:
                yield f"命令超时（{timeout}s）\n"
            except Exception as e:
                yield f"命令执行失败: {e}\n"

        @staticmethod
        async def _collect_stream(stream, prefix=""):
            """从异步流收集行"""
            chunks = []
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip() + "\n"
                if text.strip():
                    chunks.append(f"{prefix}{text}")
            return chunks

        def _validate_command(self, cmd: str) -> str:
            """
            检查命令是否包含危险操作

            对 Unix 类环境额外执行 shlex 语法校验。
            匹配到危险模式时返回安全提示命令（不执行原命令）。
            """
            cmd_lower = cmd.lower()
            for pattern, desc in DESTRUCTIVE_SHELL_PATTERNS:
                if re.search(pattern, cmd_lower):
                    logger.warning("安全拦截 [%s]: %s", desc, cmd[:100])
                    return (
                        f"echo '安全拦截: 检测到危险操作 [{desc}]'\n"
                        f"echo '如需执行请使用明确的、无风险的命令参数'"
                    )

            # Unix-like 环境：shlex 语法校验
            if self._is_unix_like:
                try:
                    shlex.split(cmd)
                except ValueError as e:
                    logger.warning("Shell 语法异常: %s (cmd=%s)", e, cmd[:80])
                    return f"echo '安全拦截: Shell 语法错误 ({e})'"
            return cmd

        def _harden_command(self, cmd: str) -> str:
            """
            自动修复交互性命令

            Windows 原生环境（cmd.exe）：
            - date → date /T（避免打开交互日期设置对话框）
            - 跳过所有 Linux 特有修复

            Linux/WSL/Git Bash 环境：
            - apt install → 加 DEBIAN_FRONTEND + -y
            - yum/dnf/zypper install → 加 -y
            - curl | bash → 加警告
            """
            cmd = cmd.strip()
            if not self._is_unix_like:
                # Windows date 命令适配：date → date /T
                stripped_lower = cmd.strip().lower()
                if stripped_lower == "date":
                    cmd = "date /T"
                # curl|bash 安全提示
                if "curl" in cmd and "|" in cmd and "bash" in cmd:
                    cmd = f"echo '[安全] 正在执行远程脚本...' && {cmd}"
                return cmd
            # apt install → 加 DEBIAN_FRONTEND + -y
            if cmd.startswith("apt install") or cmd.startswith("apt-get install"):
                if "-y" not in cmd and "--yes" not in cmd:
                    cmd = cmd.replace("apt install", "DEBIAN_FRONTEND=noninteractive apt install -y", 1)
                    cmd = cmd.replace("apt-get install", "DEBIAN_FRONTEND=noninteractive apt-get install -y", 1)
            # yum/dnf install → 加 -y
            for pkg_mgr in ["yum install", "dnf install", "zypper install"]:
                if cmd.startswith(pkg_mgr) and "-y" not in cmd:
                    cmd = cmd.replace(pkg_mgr, f"{pkg_mgr} -y", 1)
            # curl | bash → 增加警告提示（不阻断）
            if "curl" in cmd and "|" in cmd and "bash" in cmd:
                cmd = f"echo '[安全] 正在执行远程脚本...' && {cmd}"
            return cmd

        @staticmethod
        def _smart_truncate(stdout: str, stderr: str, limit: int = 8000) -> str:
            """智能截断：保留头部 4000 + 尾部 4000"""
            output = stdout
            if stderr:
                output += f"\n[stderr]\n{stderr}"
            if len(output) <= limit:
                return output
            half = limit // 2
            return output[:half] + f"\n...（中间 {len(output) - limit} 字符已截断）...\n" + output[-half:]

    class FileReadTool(BaseTool):
        """读取文件（沙箱限制，仅可读项目目录内文件）"""
        name = "file_read"
        description = "读取指定文件的内容（仅限项目目录内）"
        parameters = {
            "type": "object", "properties": {
                "path": {"type": "string", "description": "文件路径（相对或绝对路径，必须在项目目录内）"},
            }, "required": ["path"],
        }

        async def execute(self, path: str) -> str:
            try:
                safe_path = _resolve_safe_path(path, allow_write=False)
                with open(safe_path, "r", encoding="utf-8") as f:
                    return f.read()[:10000]
            except ValueError as e:
                return f"读取失败: {e}"
            except FileNotFoundError:
                return f"文件不存在: {path}"
            except Exception as e:
                return f"读取失败: {e}"

    class FileWriteTool(BaseTool):
        """写入文件（沙箱限制，仅可写项目目录内文件）"""
        name = "file_write"
        description = "写入内容到文件（覆盖模式，仅限项目目录内，禁止修改系统文件）"
        parameters = {
            "type": "object", "properties": {
                "path": {"type": "string", "description": "文件路径（相对或绝对路径，必须在项目目录内）"},
                "content": {"type": "string", "description": "文件内容"},
            }, "required": ["path", "content"],
        }

        async def execute(self, path: str, content: str) -> str:
            try:
                safe_path = _resolve_safe_path(path, allow_write=True)
                # 确保父目录存在
                os.makedirs(os.path.dirname(safe_path), exist_ok=True)
                with open(safe_path, "w", encoding="utf-8") as f:
                    f.write(content)
                return f"已写入 {len(content)} 字符到 {safe_path}"
            except ValueError as e:
                return f"写入失败: {e}"
            except Exception as e:
                return f"写入失败: {e}"

    return [BashTool(), FileReadTool(), FileWriteTool()]


def create_network_tools() -> list:
    """
    创建联网工具集

    包含：
    - http_request:   HTTP 客户端
    - web_search:     Web 搜索
    """
    from tools.http_client import HttpRequestTool
    from tools.web_search import WebSearchTool
    return [HttpRequestTool(), WebSearchTool()]


# ----------------------------------------------------------------
# 基础设施初始化
# ----------------------------------------------------------------

def create_llm(config: dict):
    """创建 LLM 实例"""
    from agent.llm import OpenAILLM
    return OpenAILLM(
        model=config["model"],
        api_key=config["api_key"] or None,
        base_url=config["base_url"] or None,
    )


async def create_knowledge_system(config: dict):
    """
    创建知识系统（KnowledgeStore + EmbeddingService + KnowledgeBridge）

    根据 config 自动选择存储后端：
    - file:   FileBackedStore（推荐个人用，重启不丢）
    - milvus: MilvusStore（大规模部署）
    - memory: InMemoryStore（开发测试）
    """
    from knowledge.store import create_store
    from knowledge.embedding import EmbeddingService
    from knowledge.bridge import KnowledgeBridge

    # 1. 知识存储
    store_mode = config["knowledge_store"]
    if store_mode == "milvus":
        store = create_store("milvus",
            host=config["milvus_host"],
            port=config["milvus_port"],
        )
    elif store_mode == "file":
        store = create_store("file",
            file_path=config["knowledge_file"],
        )
    else:
        store = create_store("memory")

    connected = await store.connect()
    if not connected:
        logger.warning("知识存储连接失败，使用内存模式回退")
        store = create_store("memory")
        await store.connect()

    # 2. 向量化服务（用 API key 尝试 OpenAI embedding）
    emb = EmbeddingService(api_key=config["api_key"], base_url=config["base_url"])

    # 3. 知识桥梁
    bridge = KnowledgeBridge(store=store, embedding=emb)

    logger.info("知识系统就绪: 存储=%s, embedding=%s, 条目=%d",
                store_mode, emb._backend, await store.count())

    return store, emb, bridge


async def create_agent_system(config: dict, session_store=None):
    """
    创建完整 Agent 系统（工具 + 注册中心 + 调度器 + 记忆 + 元认知循环）

    自动集成：
    - ContextCompressor（上下文压缩，context_window 从 config 获取）
    - IterationBudget（迭代预算控制）
    - 清理钩子注册（供 graceful shutdown 使用）

    Args:
        config: 配置字典
        session_store: 可选的 SessionStore 实例（用于会话历史工具）

    Returns:
        (MetaAgentLoop, KnowledgeBridge)
    """
    from tools.registry import ToolRegistry
    from tools.dispatcher import ToolDispatcher
    from memory.memory_manager import FileMemoryProvider
    from harness.context_compressor import ContextCompressor
    from harness.iteration_control import IterationBudget

    # 1. LLM
    llm = create_llm(config)

    # 2. 工具（传入 config 以获取沙箱路径等配置）
    tools = create_default_tools(config) + create_network_tools()

    # 添加会话历史工具（如果提供了 SessionStore）
    if session_store:
        from tools.session_store import RecentSessionsTool
        tools.append(RecentSessionsTool(store=session_store))

    # 添加后台任务工具（模块级单例，保证跨调用共享）
    from tools.task_queue import TaskQueueManager, create_task_queue_tools
    if not hasattr(create_agent_system, "_task_queue"):
        create_agent_system._task_queue = TaskQueueManager()
    tools.extend(create_task_queue_tools(create_agent_system._task_queue))

    registry = ToolRegistry()
    for tool in tools:
        registry.register_from_basetool(tool, toolset="default")
    dispatcher = ToolDispatcher(registry=registry)

    # 3. 上下文压缩器（自动适配模型上下文窗口）
    compressor = ContextCompressor(
        llm=llm,
        context_length=config["context_window"],
        trigger_ratio=0.75,
        protect_first=2,
        protect_last=4,
    )

    # 4. 迭代预算
    budget = IterationBudget(
        max_iterations=config["max_iterations"],
        max_tokens=min(config["context_window"] * 4, 500_000),
        max_time=1800,
    )

    # 5. 记忆
    memory = FileMemoryProvider(base_path=".")

    # 6. 知识系统
    store, emb, knowledge_bridge = await create_knowledge_system(config)

    # 7. 元认知循环（内部自动注册元认知工具）
    from agent.meta_loop import MetaAgentLoop
    loop = MetaAgentLoop(
        llm=llm,
        tools=tools,
        registry=registry,
        dispatcher=dispatcher,
        memory_provider=memory,
        skill_loader=None,  # 后续可加载已有 Skills
        max_iterations=config["max_iterations"],
        skills_dir="skills",
        budget=budget,
        compressor=compressor,
    )

    # 8. 将 MetaAgentLoop 内部的 capability_bridge 共享给 KnowledgeBridge
    knowledge_bridge.capability_bridge = loop.capability_bridge

    # 将 compressor、budget、knowledge_bridge、store 挂到 loop 上（供清理和展示）
    loop.knowledge_bridge = knowledge_bridge
    loop.store = store
    loop.compressor = compressor
    loop.budget = budget

    return loop, knowledge_bridge


# ----------------------------------------------------------------
# 状态显示
# ----------------------------------------------------------------

def display_state(state) -> None:
    """在终端显示 Agent 状态"""
    if state.type == "planning":
        print(f"\n📋 计划: {state.plan[:200]}...")
        if state.sub_goals:
            for i, g in enumerate(state.sub_goals, 1):
                print(f"   {i}. {g}")

    elif state.type == "constraining":
        if state.constraints:
            print(f"\n🔒 自我约束 ({len(state.constraints)} 条):")
            for c in state.constraints:
                print(f"   [{c['scope']}] {c['rule']}")

    elif state.type == "capability_request":
        print(f"\n🔧 能力请求: {state.missing_capability}")
        print(f"   用途: {state.for_task}")
        print(f"   建议: {state.suggested_implementation or '(无)'}")
        print(f"   状态: {state.status}")

    elif state.type == "thinking":
        print(f"\n💭 思考中...", end="", flush=True)

    elif state.type == "tool_call":
        print(f"\n🔧 调⽤工具: {state.tool_name}")

    elif state.type == "tool_result":
        if getattr(state, "partial", False):
            # 流式输出：不换行，实时显示
            print(str(state.result), end="", flush=True)
        else:
            preview = str(state.result)[:200]
            print(f"   → {preview}")

    elif state.type == "reflecting":
        print(f"\n🔄 反思: {state.reflection[:200]}...")
        if state.lessons:
            print(f"   经验 ({len(state.lessons)} 条)")
        if state.skills_created:
            print(f"   📚 创建 Skill: {state.skills_created}")

    elif state.type == "final":
        print(f"\n✅ {state.content}")

    elif state.type == "error":
        print(f"\n❌ 错误: {state.error}")


# ----------------------------------------------------------------
# 任务执行
# ----------------------------------------------------------------

async def run_task(task: str, config: dict, knowledge_bridge=None, store=None, session_store=None,
                   loop=None, kb=None, existing_messages=None, show_banner=True) -> list[dict]:
    """执行单个任务

    Args:
        task: 用户输入
        config: 配置
        knowledge_bridge: 知识桥（兼容旧参数名）
        store: 知识存储（兼容旧参数名）
        session_store: 会话存储
        loop: 复用的 MetaAgentLoop 实例（不传则新建）
        kb: 复用的 KnowledgeBridge（不传则新建）
        existing_messages: 已有对话历史（多轮续传）
        show_banner: 是否显示启动横幅和知识库统计（多轮对话中建议仅首轮显示）

    Returns:
        list[dict]: 本轮对话累积的消息列表
    """
    from agent.types import CapabilityRequestState

    # 复用或新建 Agent 系统
    if loop is None or kb is None:
        loop, kb = await create_agent_system(config)

    # 保存用户输入到会话
    if session_store:
        await session_store.append("user", task)

    if show_banner:
        print(f"\n{'='*50}")
        print(f"  Agent 启动")
        print(f"  模型: {config['model']}")
        lines = []
        if store:
            lines.append(f"  知识库: {type(store).__name__} ({await store.count()} 条目)")
        if kb:
            lines.append(f"  Bridge 命中: {kb.stats['direct_hits']} | 学习: {kb.stats['learned_count']}")
        if session_store and session_store.current_session_id:
            lines.append(f"  会话: {session_store.current_session_id}")
        for l in lines:
            print(f"  {l}")
        print(f"{'='*50}\n")

    final_content = ""
    accumulated = list(existing_messages) if existing_messages else []

    # 构建系统提示词——告诉 Agent 自己是谁（仅在首轮注入）
    system_prompt = None if existing_messages else (
        "你是一个元认知 Agent 框架（Meta-Cognitive Agent Framework），"
        "不是通用的 AI 聊天助手。\n\n"
        "## 你的架构\n"
        "- 你运行在一个 Plan→Constrain→Execute→Reflect 的自主循环中\n"
        "- 你拥有工具调用能力（Shell、文件读写、HTTP 请求、网络搜索）\n"
        "- 你配备知识系统（KnowledgeBridge），可以从经验中学习、检索已有知识\n"
        "- 你支持后台任务队列，可以异步执行长时间操作\n"
        "- 你的会话会自动持久化，支持 --resume 恢复\n\n"
        "## 你的工作方式\n"
        "- 用户给你一个任务，你自主规划、执行、反思\n"
        "- 如果缺少必要能力，使用 request_capability 申请\n"
        "- 每次任务完成后调用 learn_skill 沉淀可复用的知识\n"
        "- 你的工具集包括 bash、file_read、file_write、http_request、web_search、submit_task 等\n\n"
        "## 行为准则\n"
        "- 如实回答——你是 Agent 框架，不是 Claude 或 ChatGPT\n"
        f"- 当前底层模型: {config['model']}，提供商: {config['provider']}\n"
        "- 不清楚时直接说不知道，不要假装有未配置的能力"
    )

    async for state in loop.run(task, system_prompt=system_prompt, existing_messages=existing_messages):
        # 拦截能力请求 → 先查知识库
        if isinstance(state, CapabilityRequestState) and state.status == "pending":
            if kb:
                print(f"\n🔍 正在知识库搜索: {state.missing_capability}...")
                result = await kb.discover(
                    need=state.missing_capability,
                    need_type=state.capability_type,
                )
                if result.status == "found_direct" and result.entry:
                    load_result = await kb.load_into_runtime(result.entry)
                    print(f"   ✅ 已从知识库加载: {load_result['message']}")
                    continue
                elif result.status == "found_similar":
                    print(f"   📎 找到相似参考:")
                    for r in result.similar_results[:2]:
                        print(f"      - {r.entry.name} (相似度: {r.score:.1%})")

        display_state(state)

        # 记录最终回复
        if state.type == "final":
            final_content = state.content
            if session_store and final_content:
                await session_store.append("assistant", final_content)

        # 如果 LLM 调用了 learn_skill，自动学习
        if state.type == "final" and state.content and kb:
            print(f"\n📚 正在从本次任务中学习...")
            entry = await kb.learn({
                "need": task,
                "source": "agent_execution",
                "user_input": state.content,
                "result": state.content,
                "type": "skill",
                "name": f"learned-{task[:20].lower().replace(' ', '-')}",
            })
            if entry:
                print(f"   ✅ 已学习新知识: {entry.name}")
            else:
                print(f"   ℹ️  未提取到可沉淀的知识")

    # 显示知识库统计（仅在首轮显示）
    if show_banner and kb:
        print(f"\n{'='*50}")
        print(f"  知识库统计:")
        print(f"    发现请求: {kb.stats['discovery_count']}")
        print(f"    直接命中: {kb.stats['direct_hits']}")
        print(f"    用户回退: {kb.stats['user_fallback']}")
        print(f"    已学习:   {kb.stats['learned_count']}")
        if store:
            print(f"    总条目:   {await store.count()}")
        print(f"{'='*50}\n")

    # 累积对话历史（用于多轮续传）
    try:
        accumulated = list(loop.inner_loop._messages) if hasattr(loop, 'inner_loop') else []
    except Exception:
        accumulated = []

    return accumulated


# ----------------------------------------------------------------
# 资源管理 & 清理
# ----------------------------------------------------------------

_cleanup_hooks: list = []


def register_cleanup(hook):
    """注册清理钩子（支持同步和异步）"""
    _cleanup_hooks.append(hook)


async def cleanup_all():
    """执行所有注册的清理钩子"""
    for hook in _cleanup_hooks:
        try:
            if inspect.iscoroutinefunction(hook):
                await hook()
            else:
                hook()
        except Exception as e:
            logger.warning("清理钩子执行失败: %s", e)


# ----------------------------------------------------------------
# 异步主入口
# ----------------------------------------------------------------

_shutting_down = False


async def async_main():
    """异步主入口，统一管理生命周期和资源清理"""
    global _shutting_down

    # 压制嘈杂的模块日志（httpx 请求行等）
    _suppress_noisy_loggers()

    parser = argparse.ArgumentParser(description="Meta-Cognitive Agent")
    parser.add_argument("--task", "-t", type=str, help="单次任务")
    parser.add_argument("--interactive", "-i", action="store_true", help="交互模式")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    parser.add_argument("--resume", type=str, default="", help="恢复指定会话历史")
    parser.add_argument("--list-sessions", action="store_true", help="列出所有会话")

    args = parser.parse_args()
    config = load_config()

    # 注册信号处理器（graceful shutdown）
    _setup_signal_handlers()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # === 会话存储 ===
    from tools.session_store import SessionStore
    session_store = SessionStore(session_dir=".sessions")

    # 列出会话
    if args.list_sessions:
        sessions = session_store.list_sessions()
        if not sessions:
            print("暂无会话记录。")
            return
        print(f"\n{'='*50}")
        print(f"  会话列表（共 {len(sessions)} 个）")
        print(f"{'='*50}")
        for s in sessions:
            print(f"  {s['id']}")
            print(f"    时间: {s['time']}")
            print(f"    摘要: {s['summary'][:60] if s['summary'] else '(空)'}")
            print()
        return

    # 恢复会话
    if args.resume:
        messages = session_store.load_session(args.resume)
        if not messages:
            print(f"⚠️  未找到会话: {args.resume}")
            print("   使用 --list-sessions 查看可用会话")
            return
        print(f"📂 已恢复会话 {args.resume}（{len(messages)} 条消息）")
    else:
        session_store.create_session()

    if not args.task and not args.interactive:
        parser.print_help()
        print("\n请提供 --task 或 --interactive")
        sys.exit(1)

    # 检查 API key
    if not config["api_key"]:
        print("⚠️  未设置 OPENAI_API_KEY")
        print("   你可以:\n"
              "   1. export OPENAI_API_KEY=sk-xxx\n"
              "   2. 使用 .env 文件\n"
              "   3. 设置 OPENAI_BASE_URL 指向兼容 API")

    try:
        if args.task:
            await run_task(args.task, config, session_store=session_store)

        elif args.interactive:
            session_id = session_store.current_session_id or "?"
            print(f"交互模式（输入 exit 退出） [会话: {session_id}]\n")

            # 预先创建 Agent 系统（保持对话状态，避免每轮重建）
            _interactive_loop, _interactive_kb = await create_agent_system(config)
            _existing_msgs: list[dict] | None = None
            _is_first_turn = True

            while not _shutting_down:
                try:
                    user_input = input("> ")
                    if user_input.lower() in ("exit", "quit", "q"):
                        await session_store.append("user", user_input)
                        break
                    if user_input.strip():
                        _existing_msgs = await run_task(
                            user_input.strip(), config,
                            session_store=session_store,
                            loop=_interactive_loop,
                            kb=_interactive_kb,
                            existing_messages=_existing_msgs,
                            show_banner=_is_first_turn,
                        )
                        _is_first_turn = False
                except (KeyboardInterrupt, EOFError):
                    break
    finally:
        # ---- 资源清理 ----
        print("\n\n正在清理资源...")
        if hasattr(create_agent_system, "_task_queue"):
            try:
                await create_agent_system._task_queue.shutdown()
                logger.info("后台任务队列已关闭")
            except Exception as e:
                logger.warning("后台任务队列关闭失败: %s", e)
        await cleanup_all()
        print("清理完成。")


# ----------------------------------------------------------------
# 信号处理器
# ----------------------------------------------------------------

def _setup_signal_handlers():
    """注册 SIGTERM/SIGINT 信号处理器（Unix only）"""
    try:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(
                    sig,
                    lambda s=sig: asyncio.create_task(_on_shutdown_signal(s)),
                )
            except NotImplementedError:
                pass  # Windows 不支持 add_signal_handler
        logger.debug("信号处理器已注册 (SIGTERM, SIGINT)")
    except RuntimeError:
        pass  # 没有运行中的事件循环


async def _on_shutdown_signal(sig):
    """收到退出信号时的处理"""
    global _shutting_down
    if _shutting_down:
        return
    _shutting_down = True
    sig_name = signal.Signals(sig).name if hasattr(signal, "Signals") else str(sig)
    logger.warning("收到 %s 信号，正在退出...", sig_name)
    print(f"\n⚠️  收到 {sig_name} 信号，正在安全退出...")


# ----------------------------------------------------------------
# 同步入口
# ----------------------------------------------------------------

def main():
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\n\n用户中断，正在退出...")
    except Exception as e:
        logger.exception("未预期的错误: %s", e)
        print(f"\n❌ 致命错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
