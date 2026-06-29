"""
SubAgent 并行执行系统
=====================
实现委托任务（delegate_task）的并行子 Agent 执行机制。

核心组件：
- DelegateResult: 委托结果数据类
- SubAgent: 轻量子 Agent ReAct 循环
- DelegateManager: 并发控制、权限隔离、超时管理
- delegate_task 工具: 供 LLM 调用的委托工具

权限隔离：子 Agent 的 blocked_tools 包含 memory/clarify/delegate_task。
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from agent.llm import BaseLLM, LLMResponse

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 常量
# ----------------------------------------------------------------

# 子 Agent 禁止使用的工具
BLOCKED_TOOLS = frozenset({"memory", "clarify", "delegate_task"})

# 默认限制
DEFAULT_MAX_CONCURRENT = 3
DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_MAX_ITERATIONS = 30
DEFAULT_MAX_DEPTH = 1


# ----------------------------------------------------------------
# 委托结果数据类
# ----------------------------------------------------------------

@dataclass
class DelegateResult:
    """
    委托任务执行结果

    记录子 Agent 的执行状态、输出和资源消耗。
    """
    goal: str = ""
    """委托任务的目标描述"""
    success: bool = False
    """是否成功完成"""
    final_answer: str = ""
    """最终回复文本"""
    error: str | None = None
    """错误信息（失败时）"""
    tool_calls_count: int = 0
    """工具调用次数"""
    iterations_used: int = 0
    """使用的迭代轮数"""
    tokens_used: int = 0
    """预估 token 消耗"""
    duration_seconds: float = 0.0
    """执行耗时（秒）"""


# ----------------------------------------------------------------
# SubAgent: 轻量子 Agent
# ----------------------------------------------------------------

class SubAgent:
    """
    轻量子 Agent

    专为委托任务设计的轻量 ReAct 循环，比完整 AgentLoop 更精简：
    - 无记忆注入
    - 无上下文压缩
    - 无中间状态 yield（直接返回最终结果）
    - 禁止调用特定工具（memory/clarify/delegate_task）
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: list[Any] | None = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        blocked_tools: set[str] | None = None,
    ):
        """
        初始化 SubAgent

        Args:
            llm: LLM 接口实例
            tools: 可用工具列表（含 BaseTool 接口即可）
            max_iterations: 最大迭代轮数
            blocked_tools: 禁止使用的工具名集合
        """
        self.llm = llm
        self.blocked = set(blocked_tools or BLOCKED_TOOLS)
        # 过滤掉被禁止的工具
        self.available_tools = [
            t for t in (tools or [])
            if hasattr(t, 'name') and t.name not in self.blocked
        ]
        self.max_iterations = max_iterations
        self._tool_map = {
            t.name: t for t in self.available_tools
        }

    async def run(self, goal: str, context: str = "") -> DelegateResult:
        """
        执行子任务

        构建独立消息队列，运行 ReAct 循环直到返回最终回复或超限。

        Args:
            goal: 任务目标
            context: 上下文信息

        Returns:
            DelegateResult: 执行结果
        """
        start_time = time.perf_counter()

        # 构建系统提示词
        system_prompt = (
            f"你是一个子 Agent，负责完成以下委托任务。\n"
            f"请聚焦任务本身，不要询问额外问题。\n"
            f"任务目标: {goal}"
        )
        if context:
            system_prompt += f"\n\n上下文信息:\n{context}"

        # 提示词末尾添加被禁工具说明
        if self.blocked:
            system_prompt += (
                f"\n\n注意: 以下工具不可用: {', '.join(sorted(self.blocked))}"
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": goal},
        ]

        # OpenAI 工具格式
        openai_tools = [
            t.to_openai_tool() for t in self.available_tools
        ] or None

        tool_calls_count = 0

        # ---------- ReAct 循环 ----------
        for iteration in range(self.max_iterations):
            response: LLMResponse | None = None
            try:
                response = await self.llm(messages, tools=openai_tools)
            except Exception as e:
                logger.warning("子 Agent LLM 调用失败: %s", e)
                return DelegateResult(
                    goal=goal,
                    success=False,
                    error=f"LLM 调用失败: {e}",
                    tool_calls_count=tool_calls_count,
                    iterations_used=iteration + 1,
                    duration_seconds=time.perf_counter() - start_time,
                )

            content = response.content or ""
            tool_calls = response.tool_calls

            # 空响应检查
            if not content and not tool_calls:
                logger.warning("子 Agent 空响应，跳过")
                continue

            # 无工具调用 → 最终回复
            if not tool_calls:
                return DelegateResult(
                    goal=goal,
                    success=True,
                    final_answer=content,
                    tool_calls_count=tool_calls_count,
                    iterations_used=iteration + 1,
                    duration_seconds=time.perf_counter() - start_time,
                )

            # 构建 assistant 消息（含 tool_calls）
            assistant_msg = self._build_assistant_message(content, tool_calls)
            messages.append(assistant_msg)

            # 逐个执行工具
            for tc in tool_calls:
                tool_calls_count += 1
                tool_name = tc.get("name", "")
                tool_args = tc.get("arguments", {})
                tool_call_id = tc.get("id", "")

                tool = self._tool_map.get(tool_name)
                if tool is None:
                    result = f"错误: 子 Agent 无法使用工具 '{tool_name}'（可能已被禁用）"
                else:
                    try:
                        if isinstance(tool_args, dict):
                            result = await tool.execute(**tool_args)
                        else:
                            result = await tool.execute(tool_args)
                    except Exception as e:
                        result = f"工具执行错误: {e}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": str(result),
                })

        # 超限
        return DelegateResult(
            goal=goal,
            success=False,
            error=f"超过最大迭代次数 {self.max_iterations}",
            tool_calls_count=tool_calls_count,
            iterations_used=self.max_iterations,
            duration_seconds=time.perf_counter() - start_time,
        )

    def _build_assistant_message(
        self,
        content: str,
        tool_calls: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        构建 assistant 消息（含 tool_calls）

        Args:
            content: 回复文本
            tool_calls: 工具调用列表

        Returns:
            dict: OpenAI 格式的 assistant 消息
        """
        message: dict[str, Any] = {"role": "assistant", "content": content}
        openai_tool_calls = []
        for tc in tool_calls:
            args = tc.get("arguments", {})
            if isinstance(args, dict):
                args_str = json.dumps(args, ensure_ascii=False)
            else:
                args_str = str(args)
            openai_tool_calls.append({
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": tc.get("name", ""),
                    "arguments": args_str,
                },
            })
        if openai_tool_calls:
            message["tool_calls"] = openai_tool_calls
        return message


# ----------------------------------------------------------------
# DelegateManager: 并发管理
# ----------------------------------------------------------------

class DelegateManager:
    """
    委托管理器

    负责：
    - 创建子 Agent 实例
    - 控制并发上限（asyncio.Semaphore）
    - 执行超时控制
    - 委托深度限制
    - 权限隔离（通过 blocked_tools）

    Usage:
        manager = DelegateManager(llm=my_llm, tools=all_tools)
        result = await manager.delegate_task(
            goal="计算 1+1",
            role="leaf",
        )
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: list[Any] | None = None,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        max_depth: int = DEFAULT_MAX_DEPTH,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        blocked_tools: set[str] | None = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ):
        """
        初始化 DelegateManager

        Args:
            llm: LLM 接口实例（子 Agent 共享同一 LLM）
            tools: 可用工具列表
            max_concurrent: 最大并发子 Agent 数
            max_depth: 允许的最大委托深度
            timeout: 子 Agent 执行超时（秒）
            blocked_tools: 子 Agent 禁止使用的工具
            max_iterations: 子 Agent 最大迭代轮数
        """
        self.llm = llm
        self.tools = tools or []
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.max_concurrent = max_concurrent
        self.max_depth = max_depth
        self.timeout = timeout
        self.blocked_tools = set(blocked_tools or BLOCKED_TOOLS)
        self.max_iterations = max_iterations

        # 统计
        self.total_delegations = 0
        self.active_delegations: set[str] = set()

    async def delegate_task(
        self,
        goal: str,
        context: str = "",
        role: str = "leaf",
        current_depth: int = 0,
    ) -> DelegateResult:
        """
        执行委托任务

        创建一个子 Agent 并在并发限制下执行。

        Args:
            goal: 任务目标描述
            context: 上下文信息（可选）
            role: 角色（leaf / orchestrator）
            current_depth: 当前委托深度（内部使用）

        Returns:
            DelegateResult: 执行结果
        """
        self.total_delegations += 1

        # ----- 深度检查 -----
        if current_depth >= self.max_depth:
            logger.warning("委托深度超限: %d >= %d", current_depth, self.max_depth)
            return DelegateResult(
                goal=goal,
                success=False,
                error=f"超出委托深度限制（最大 {self.max_depth} 层）",
            )
        delegation_id = f"sub_{self.total_delegations}"
        self.active_delegations.add(delegation_id)

        # 创建子 Agent（排除被禁工具）
        sub_tools = [
            t for t in self.tools
            if hasattr(t, 'name') and t.name not in self.blocked_tools
        ]

        # 如果是 orchestrator 角色，允许下一层委托
        if role == "orchestrator":
            sub_tools.append(_create_delegate_tool_for_sub(self, current_depth + 1))

        sub_agent = SubAgent(
            llm=self.llm,
            tools=sub_tools,
            max_iterations=self.max_iterations,
            blocked_tools=self.blocked_tools,
        )

        # ----- 并发限流 + 超时 -----
        async with self.semaphore:
            logger.debug(
                "委托任务开始 [%s] goal=%s depth=%d active=%d",
                delegation_id, goal[:50], current_depth,
                self.max_concurrent - self.semaphore._value + 1,
            )
            try:
                result = await asyncio.wait_for(
                    sub_agent.run(goal, context),
                    timeout=self.timeout,
                )
                logger.debug(
                    "委托任务完成 [%s] success=%s iter=%d",
                    delegation_id, result.success, result.iterations_used,
                )
                return result

            except asyncio.TimeoutError:
                logger.warning("委托任务超时 [%s] %ds", delegation_id, self.timeout)
                return DelegateResult(
                    goal=goal,
                    success=False,
                    error=f"执行超时（{self.timeout}s）",
                    duration_seconds=float(self.timeout),
                )
            finally:
                self.active_delegations.discard(delegation_id)


# ----------------------------------------------------------------
# delegate_task 工具定义
# ----------------------------------------------------------------

DELEGATE_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "delegate_task",
        "description": (
            "委托子任务给子 Agent 并行执行。"
            "当任务可以拆分为多个独立子任务时使用，"
            "子 Agent 会并行运行以提高效率。"
            "注意：子 Agent 无法调用 memory/clarify/delegate_task 工具。"
            "适合场景：多文件编辑、独立搜索、并行计算等。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "子任务目标，清晰描述要完成的工作",
                },
                "context": {
                    "type": "string",
                    "description": "任务上下文信息，帮助子 Agent 理解背景",
                },
                "role": {
                    "type": "string",
                    "enum": ["leaf", "orchestrator"],
                    "description": "leaf=执行者（默认），orchestrator=可继续拆分子任务",
                },
            },
            "required": ["goal"],
        },
    },
}


def create_delegate_tool(
    manager: DelegateManager,
) -> dict:
    """
    创建 delegate_task 工具

    Args:
        manager: DelegateManager 实例

    Returns:
        dict: 含 schema 和 handler 的工具定义
    """
    schema = dict(DELEGATE_TOOL_SCHEMA)

    async def handler(goal: str, context: str = "", role: str = "leaf", **kwargs: Any) -> str:
        """
        处理 delegate_task 调用

        Args:
            goal: 任务目标
            context: 上下文
            role: 角色

        Returns:
            str: 执行结果文本
        """
        result = await manager.delegate_task(
            goal=goal,
            context=context,
            role=role,
            current_depth=0,
        )

        if result.success:
            return f"子任务完成: {result.final_answer}"
        else:
            return f"子任务失败: {result.error}"

    return {
        "schema": schema,
        "handler": handler,
        "is_async": True,
    }


def _create_delegate_tool_for_sub(
    manager: DelegateManager,
    depth: int,
) -> Any:
    """
    为 orchestrator 子 Agent 创建带深度追踪的 delegate 工具

    这实际上是一个封装，让子 Agent 也可以调用 delegate_task，
    但深度自动递增以防止无限嵌套。

    Args:
        manager: DelegateManager
        depth: 当前深度

    Returns:
        BaseTool 兼容的委托工具
    """
    from tools.base import BaseTool

    class SubDelegateTool(BaseTool):
        """子 Agent 可用的委托工具（深度受限）"""
        name = "delegate_task"
        description = DELEGATE_TOOL_SCHEMA["function"]["description"]
        parameters = DELEGATE_TOOL_SCHEMA["function"]["parameters"]

        async def execute(self, goal: str, context: str = "", role: str = "leaf") -> str:
            result = await manager.delegate_task(
                goal=goal,
                context=context,
                role=role,
                current_depth=depth,
            )
            if result.success:
                return f"子任务完成: {result.final_answer}"
            return f"子任务失败: {result.error}"

    return SubDelegateTool()
