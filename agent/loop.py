"""
Agent Loop — ReAct 主循环
=========================
实现 Think → Act → Observe 迭代循环，包含六重保障：
1. 迭代预算（max_iterations）
2. 可中断（Generator yield 中间状态）
3. 上下文压缩（集成 ContextCompressor）
4. 错误重试（_api_call_with_retry）
5. 空响应防护（连续空响应终止）
6. 工具修复（ToolDispatcher 五策略模糊匹配 + 参数修复）

集成记忆系统（FileMemoryProvider）和上下文压缩器（ContextCompressor）。

Usage:
    loop = AgentLoop(llm=my_llm, tools=[my_tool])
    async for state in loop.run("你好"):
        if state.type == "final":
            print(state.content)
"""

import asyncio
import json
import logging
from typing import Any, AsyncGenerator

from agent.types import (
    AgentState,
    ErrorState,
    FinalState,
    ThinkingState,
    ToolCallState,
    ToolResultState,
)
from agent.llm import BaseLLM, LLMResponse
from tools.base import BaseTool

logger = logging.getLogger(__name__)


class AgentLoop:
    """
    ReAct 主循环

    按照 Think → Act → Observe 模式迭代：
    1. **THINK**: 调用 LLM，传入当前消息历史和可用工具
    2. **ACT**: 解析 LLM 返回的 tool_calls，逐个执行对应工具
    3. **OBSERVE**: 将工具执行结果追加到消息历史
    4. 重复直到 LLM 返回纯文本回复（无 tool_calls）或达到迭代上限
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: list[BaseTool] | None = None,
        max_iterations: int = 90,
        max_retries: int = 3,
        max_empty_responses: int = 2,
        retry_delay: float = 1.0,
        memory_provider: Any | None = None,
        compressor: Any | None = None,
        dispatcher: Any | None = None,
        budget: Any | None = None,
        capability_bridge: Any | None = None,
        max_messages: int = 80,
    ):
        """
        初始化 AgentLoop

        Args:
            llm: LLM 接口实例，需遵循 BaseLLM 协议
            tools: 可用工具列表
            max_iterations: 最大迭代次数（六重保障之一）
            max_retries: API 调用最大重试次数
            max_empty_responses: 连续空响应最大次数
            retry_delay: 重试等待时间基数（秒）
            memory_provider: FileMemoryProvider 实例（可选）
            compressor: ContextCompressor 实例（可选）
            dispatcher: ToolDispatcher 实例（可选，启用工具名修复/参数修复）
            budget: IterationBudget 实例（可选，三重预算控制+震荡检测）
            capability_bridge: CapabilityBridge 实例（可选，能力请求拦截）
            max_messages: 消息数硬上限，超过时强制压缩（默认 80）
        """
        self.llm = llm
        self.tool_registry: dict[str, BaseTool] = {
            tool.name: tool for tool in (tools or [])
        }
        self.max_iterations = max_iterations
        self.max_retries = max_retries
        self.max_empty_responses = max_empty_responses
        self.retry_delay = retry_delay

        # 记忆系统（可选）
        self.memory_provider = memory_provider
        self._memory_injected = False

        # 上下文压缩器（可选）
        self.compressor = compressor

        # 工具调度器（可选，启用工具名修复和参数修复）
        self.dispatcher = dispatcher

        # 迭代预算（可选，三重预算+震荡检测）
        self.budget = budget

        # 能力桥梁（可选，拦截能力/权限请求）
        self.capability_bridge = capability_bridge

        # 上下文硬上限（超过此消息数强制压缩）
        self.max_messages = max_messages

        # 运行时状态
        self._messages: list[dict[str, Any]] = []
        self._empty_count: int = 0

    # ----------------------------------------------------------------
    # 内部辅助方法
    # ----------------------------------------------------------------

    def _get_openai_tools(self) -> list[dict[str, Any]]:
        """将工具注册表转为 OpenAI 工具格式列表"""
        return [tool.to_openai_tool() for tool in self.tool_registry.values()]

    def _find_tool(self, name: str) -> BaseTool | None:
        """
        按名称查找工具（当前仅精确匹配）

        Args:
            name: 工具名

        Returns:
            BaseTool | None: 找到的工具实例，未找到返回 None
        """
        # 模糊匹配由 ToolDispatcher 处理（五策略），此处仅做精确匹配
        return self.tool_registry.get(name)

    def _has_memory_block(self) -> bool:
        """
        检查消息中是否已包含 <memory-context> 围栏

        Returns:
            bool: 已包含返回 True
        """
        for msg in self._messages:
            content = msg.get("content", "")
            if isinstance(content, str) and "<memory-context>" in content:
                return True
        return False

    def _inject_memory(self) -> None:
        """
        注入记忆上下文到消息列表

        在每轮开始时调用，若尚未注入则从 memory_provider 预取记忆，
        包装为 <memory-context> 围栏后追加到消息列表末尾。
        """
        if self._memory_injected or not self.memory_provider:
            return
        if self._has_memory_block():
            self._memory_injected = True
            return
        if not self._messages:
            return

        memory_text = self.memory_provider.prefetch_all()
        if not memory_text:
            self._memory_injected = True
            return

        memory_block = self.memory_provider.build_memory_context_block(memory_text)
        # 注入为 system 消息（放在最后，紧邻 user 消息）
        self._messages.append({"role": "system", "content": memory_block})
        self._memory_injected = True
        logger.debug("记忆上下文已注入 (%d 字符)", len(memory_block))

    def _build_assistant_message(
        self,
        content: str,
        tool_calls: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        构建 assistant 消息（含 tool_calls），用于追加到消息历史

        Args:
            content: LLM 回复文本
            tool_calls: tool_calls 列表 [{"name", "arguments", "id"}, ...]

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
    # API 调用（带重试 + 压缩）
    # ----------------------------------------------------------------

    async def _api_call_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """
        带重试机制的 LLM API 调用

        调用前先执行上下文压缩（若配置了 compressor）。
        使用 error_classifier 分类错误以决定重试行为和退避策略。
        指数退避：delay × (attempt + 1)

        Args:
            messages: 消息列表
            tools: OpenAI 格式工具列表

        Returns:
            LLMResponse: LLM 响应

        Raises:
            Exception: 所有重试均失败时抛出最后一次异常
        """
        # ---------- 硬阈值截断（超过消息数上限时强制裁剪） ----------
        if len(messages) > self.max_messages:
            logger.warning(
                "上下文超限: %d > %d，强制裁剪",
                len(messages), self.max_messages,
            )
            # 保留: system(首条) + user(首条) + 最近 max_messages/2 条
            keep = self.max_messages // 2
            head: list[dict] = []
            tail: list[dict] = messages[-keep:]
            for msg in messages:
                if msg["role"] in ("system",):
                    head.append(msg)
                elif msg["role"] == "user" and not head:
                    head.append(msg)
                    break
                elif not head:
                    continue
                else:
                    break
            # 如果头部裁剪后总和还超限，只保留尾部
            trimmed = head + tail if len(head) + len(tail) <= self.max_messages else tail
            self._messages[:] = trimmed
            messages = self._messages
            logger.info("上下文已裁剪: %d → %d 条", len(messages), len(trimmed))

        # ---------- 上下文压缩（仅在未超限时由 compressor 策略决定） ----------
        if self.compressor and not getattr(self, "_compressing", False):
            try:
                self._compressing = True
                compressed = await self.compressor.check_and_compress(messages)
                if compressed is not messages:
                    logger.info(
                        "上下文压缩: %d → %d 条消息",
                        len(messages), len(compressed),
                    )
                    # 更新外部引用
                    self._messages[:] = compressed
                    messages = self._messages
            except Exception as e:
                logger.warning("上下文压缩失败: %s", e)
            finally:
                self._compressing = False

        # ---------- LLM 调用（带错误分类重试） ----------
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return await self.llm(messages, tools=tools)
            except Exception as e:
                last_error = e
                # 使用错误分类器
                classified = self._classify_llm_error(e)
                logger.warning(
                    "API 调用失败（第 %d/%d 次）: %s [%s, retryable=%s]",
                    attempt + 1,
                    self.max_retries,
                    e,
                    classified.reason.value,
                    classified.retryable,
                )

                if not classified.retryable or attempt >= self.max_retries - 1:
                    break

                # 根据错误类型计算退避延迟
                from harness.error_classifier import get_backoff_delay
                delay = get_backoff_delay(classified, attempt)
                await asyncio.sleep(delay)

        # 所有重试均失败
        raise last_error  # type: ignore

    def _classify_llm_error(self, error: Exception) -> Any:
        """
        分类 LLM 错误

        Args:
            error: 异常对象

        Returns:
            ClassifiedError: 分类结果
        """
        try:
            from harness.error_classifier import classify_error
            return classify_error(error, provider="openai")
        except ImportError:
            # 回退：无分类器时默认可重试
            from types import SimpleNamespace
            dummy = SimpleNamespace()
            dummy.reason = "unknown"
            dummy.retryable = True
            dummy.suggested_action = "重试"
            return dummy

    # ----------------------------------------------------------------
    # 主循环
    # ----------------------------------------------------------------

    async def run(
        self,
        user_input: str,
        system_prompt: str | None = None,
        existing_messages: list[dict] | None = None,
    ) -> AsyncGenerator[AgentState, None]:
        """
        ReAct 主循环（异步生成器）

        每步 yield 当前状态，调用方可根据状态类型做相应处理：
        - 'thinking':  正在调用 LLM，可展示加载指示器
        - 'tool_call':  正在执行工具，可展示工具名和参数
        - 'tool_result': 工具执行完成，可展示结果
        - 'final':      最终回复，循环结束
        - 'error':      发生错误，根据 recoverable 决定是否继续

        启动时自动注入长期记忆（若配置了 memory_provider）。
        每次 LLM 调用前自动执行上下文压缩（若配置了 compressor）。

        Args:
            user_input: 用户输入文本
            system_prompt: 系统提示词（可选）
            existing_messages: 已有的对话历史（用于多轮对话续传）

        Yields:
            ThinkingState: 思考中
            ToolCallState: 工具调用中
            ToolResultState: 工具执行结果
            FinalState: 最终回复
            ErrorState: 错误状态
        """
        # ---------- 初始化消息 ----------
        self._messages = []
        self._empty_count = 0
        self._memory_injected = False

        # 多轮续传：使用已有消息作为起点
        if existing_messages:
            self._messages = list(existing_messages)

        if system_prompt:
            # 避免重复注入系统提示（续传时第一条消息已是 system）
            if not existing_messages or not existing_messages[0].get("role") == "system":
                self._messages.append({"role": "system", "content": system_prompt})
        self._messages.append({"role": "user", "content": user_input})

        # 注入记忆上下文（首次）
        self._inject_memory()

        # 预生成 OpenAI 工具格式（避免每次迭代重复转换）
        openai_tools = self._get_openai_tools()
        openai_tools_arg: list[dict[str, Any]] | None = openai_tools or None

        # 重置迭代预算（若配置）
        if self.budget:
            self.budget.reset()

        # ---------- 迭代循环 ----------
        for iteration in range(1, self.max_iterations + 1):
            # ===================== 预算检查 =====================
            if self.budget:
                allowed, reason = self.budget.consume()
                if not allowed:
                    logger.warning("迭代预算耗尽: %s", reason)
                    yield ErrorState(
                        type="error",
                        error=reason,
                        iteration=iteration,
                        recoverable=False,
                    )
                    return

                # ============= 震荡检测 =============
                if self.budget.has_oscillation():
                    error_msg = (
                        f"检测到工具调用震荡（第 {iteration} 次迭代），"
                        "可能陷入死循环，终止任务"
                    )
                    logger.warning(error_msg)
                    yield ErrorState(
                        type="error",
                        error=error_msg,
                        iteration=iteration,
                        recoverable=False,
                    )
                    return
            # ===================== THINK =====================
            logger.debug("迭代 %d/%d: 调用 LLM", iteration, self.max_iterations)
            yield ThinkingState(type="thinking", content=None, iteration=iteration)

            # --- 调用 LLM（带重试 + 压缩） ---
            try:
                response: LLMResponse = await self._api_call_with_retry(
                    self._messages,
                    tools=openai_tools_arg,
                )
            except Exception as e:
                logger.error("API 调用全部重试失败: %s", e)
                yield ErrorState(
                    type="error",
                    error=f"API 调用失败: {e}",
                    iteration=iteration,
                    recoverable=True,
                )
                continue

            content: str = response.content or ""
            tool_calls: list[dict] | None = response.tool_calls

            # ===================== 空响应检查 =====================
            if not content and not tool_calls:
                self._empty_count += 1
                logger.warning("空响应（连续 %d/%d 次）", self._empty_count, self.max_empty_responses)
                if self._empty_count >= self.max_empty_responses:
                    yield ErrorState(
                        type="error",
                        error=f"连续 {self.max_empty_responses} 次空响应，终止循环",
                        iteration=iteration,
                        recoverable=False,
                    )
                    return
                continue

            self._empty_count = 0

            # ===================== 无工具调用 → FINAL =====================
            if not tool_calls:
                logger.debug("迭代 %d: 生成最终回复", iteration)
                yield FinalState(
                    type="final",
                    content=content,
                    iteration=iteration,
                )
                return

            # ===================== ACT + OBSERVE =====================
            # 将 assistant 消息（含 tool_calls）追加到历史
            assistant_msg = self._build_assistant_message(content, tool_calls)
            self._messages.append(assistant_msg)

            # 逐个执行工具
            for tc in tool_calls:
                tool_name: str = tc.get("name", "")
                tool_args: Any = tc.get("arguments", {})
                tool_call_id: str = tc.get("id", "")

                # 记录工具调用（用于震荡检测）
                if self.budget:
                    self.budget.record_tool_call(tool_name)

                # --- ACT: 执行工具 ---
                logger.debug("迭代 %d: 执行工具 %s args=%s", iteration, tool_name, tool_args)
                yield ToolCallState(
                    type="tool_call",
                    tool_name=tool_name,
                    tool_args=tool_args if isinstance(tool_args, dict) else str(tool_args),
                    tool_call_id=tool_call_id,
                    iteration=iteration,
                )

                # ---------- 能力桥梁拦截（request_capability / request_permission） ----------
                if self.capability_bridge and tool_name in ("request_capability", "request_permission"):
                    try:
                        args_dict = tool_args if isinstance(tool_args, dict) else {}
                        if tool_name == "request_capability":
                            bridge_result = await self.capability_bridge.handle_request(
                                capability_name=args_dict.get("capability_name", ""),
                                capability_type=args_dict.get("capability_type", "tool"),
                                for_task=args_dict.get("for_task", ""),
                                description=args_dict.get("description", ""),
                                suggested_implementation=args_dict.get("suggested_implementation", ""),
                            )
                        else:
                            bridge_result = await self.capability_bridge.handle_permission_request(
                                action=args_dict.get("action", ""),
                                reason=args_dict.get("reason", ""),
                                scope=args_dict.get("scope", ""),
                            )

                        request_id = bridge_result.get("request_id", "")
                        result = bridge_result.get("message", "请求已发起")

                        # 获取完整的状态对象并 yield
                        cap_state = await self.capability_bridge.get_pending_state(request_id)
                        if cap_state:
                            yield cap_state

                        # 等待外部回应
                        logger.debug("等待能力请求回应: %s", request_id)
                        await self.capability_bridge.wait_for_response(request_id)
                        status = self.capability_bridge.get_response_status(request_id)
                        result += f" [状态: {status}]"

                        if status == "approved":
                            result += " 请求已获批准，继续执行。"
                        elif status == "denied":
                            result += " 请求被拒绝。"
                        else:
                            result += " 请求未获回应。"
                    except Exception as e:
                        logger.warning("能力桥梁处理异常: %s", e)
                        result = f"能力请求处理失败: {e}"

                # 查找并执行工具（优先使用 dispatcher）
                elif self.dispatcher:
                    result_data = await self.dispatcher.execute_single_tool_call({
                        "name": tool_name,
                        "arguments": tool_args,
                        "id": tool_call_id,
                    })
                    result = result_data["result"]
                else:
                    tool = self._find_tool(tool_name)
                    if tool is None:
                        result = f"错误: 未找到工具 '{tool_name}'"
                    else:
                        try:
                            if isinstance(tool_args, dict):
                                # 检测是否支持流式执行
                                if type(tool).execute_stream is not BaseTool.execute_stream:
                                    # 流式路径：逐块 yield，同时收集完整结果
                                    full_result_parts: list[str] = []
                                    async for chunk in tool.execute_stream(**tool_args):
                                        full_result_parts.append(chunk)
                                        yield ToolResultState(
                                            type="tool_result",
                                            tool_name=tool_name,
                                            result=chunk,
                                            tool_call_id=tool_call_id,
                                            iteration=iteration,
                                            partial=True,
                                        )
                                    result = "".join(full_result_parts)
                                else:
                                    result = await tool.execute(**tool_args)
                            else:
                                result = await tool.execute(tool_args)
                        except Exception as e:
                            result = f"工具执行错误 ({tool_name}): {e!s}"

                # --- OBSERVE: 追加工具结果 ---
                yield ToolResultState(
                    type="tool_result",
                    tool_name=tool_name,
                    result=str(result),
                    tool_call_id=tool_call_id,
                    iteration=iteration,
                )

                self._messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": str(result),
                })

        # ---------- 超限终止 ----------
        yield ErrorState(
            type="error",
            error=f"超过最大迭代次数 {self.max_iterations}",
            iteration=self.max_iterations,
            recoverable=False,
        )
