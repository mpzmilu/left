"""
能力桥梁（Capability Bridge）
===========================
管理 Agent → 用户的能力需求通信。

当 Agent 在执行途中发现缺少某个能力时，通过 request_capability 工具
发起请求 → CapabilityBridge 记录请求 → 外部（用户）收到 CapabilityRequestState
→ 用户通过 submit_response() 回应 → Agent 继续执行。

能力类型：
- tool: 缺少某工具（如 mysql_query）
- skill: 缺少某技能（如 database-admin）
- permission: 缺少执行某操作的权限
"""

import asyncio
import logging
import uuid
from typing import Any

from agent.types import CapabilityRequestState

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# Tool Schemas
# ----------------------------------------------------------------

REQUEST_CAPABILITY_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "request_capability",
        "description": (
            "当你需要但缺失某个能力时调用。"
            "能力可以是工具、技能或特定操作的权限。"
            "描述你缺失什么、为什么需要、以及建议如何实现。"
            "调用后系统会向用户展示你的请求并等待回应。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "capability_name": {
                    "type": "string",
                    "description": "缺失的能力名称（如 mysql_query、database-skill）",
                },
                "capability_type": {
                    "type": "string",
                    "enum": ["tool", "skill", "permission"],
                    "description": "能力类型",
                },
                "for_task": {
                    "type": "string",
                    "description": "需要该能力完成的任务描述",
                },
                "description": {
                    "type": "string",
                    "description": "能力的详细描述",
                },
                "suggested_implementation": {
                    "type": "string",
                    "description": "建议的实现方式（可选）",
                },
            },
            "required": [
                "capability_name",
                "capability_type",
                "for_task",
            ],
        },
    },
}

REQUEST_PERMISSION_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "request_permission",
        "description": (
            "执行敏感操作前请求用户授权。"
            "当你需要执行可能需要用户确认的操作时调用。"
            "系统会向用户展示你的权限请求并等待授权。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "需要授权的操作描述",
                },
                "reason": {
                    "type": "string",
                    "description": "为什么需要执行此操作",
                },
                "scope": {
                    "type": "string",
                    "description": "操作影响范围（如 filesystem/network/data）",
                },
            },
            "required": ["action", "reason"],
        },
    },
}


# ----------------------------------------------------------------
# CapabilityBridge
# ----------------------------------------------------------------

class CapabilityBridge:
    """
    能力桥梁：Agent 与外部（用户/系统）之间的能力需求通信。

    工作流程：
    1. Agent 调用 request_capability 工具
    2. Bridge 创建请求记录，返回 pending 响应
    3. 外部通过 yield 的 CapabilityRequestState 感知请求
    4. 外部调用 submit_response() 回应
    5. Bridge 设置 asyncio.Event 唤醒等待的 Agent

    线程安全：使用 asyncio.Lock 保护请求记录。
    """

    def __init__(self):
        self._lock = asyncio.Lock()
        self._pending_requests: dict[str, _CapabilityRequest] = {}
        """request_id → _CapabilityRequest"""

    # ----------------------------------------------------------------
    # Agent 侧：处理请求
    # ----------------------------------------------------------------

    async def handle_request(
        self,
        capability_name: str,
        capability_type: str = "tool",
        for_task: str = "",
        description: str = "",
        suggested_implementation: str = "",
    ) -> dict[str, Any]:
        """
        处理 Agent 的能力请求（由工具 handler 调用）

        Args:
            capability_name: 能力名称
            capability_type: 能力类型
            for_task: 目标任务
            description: 描述
            suggested_implementation: 建议实现

        Returns:
            dict: {"status": "pending", "request_id": str, "message": str}
        """
        request_id = f"cap_{uuid.uuid4().hex[:8]}"
        req = _CapabilityRequest(
            request_id=request_id,
            capability_name=capability_name,
            capability_type=capability_type,
            for_task=for_task,
            description=description,
            suggested_implementation=suggested_implementation,
        )

        async with self._lock:
            self._pending_requests[request_id] = req

        logger.info(
            "能力请求已创建: [%s] %s (%s) 用于 %s",
            request_id, capability_name, capability_type, for_task,
        )

        return {
            "status": "pending",
            "request_id": request_id,
            "message": (
                f"已发起 '{capability_name}' ({capability_type}) 请求"
                f"[{request_id}]，等待用户回应。"
            ),
        }

    async def handle_permission_request(
        self,
        action: str,
        reason: str = "",
        scope: str = "",
    ) -> dict[str, Any]:
        """
        处理权限请求（由 request_permission 工具 handler 调用）

        Args:
            action: 操作描述
            reason: 理由
            scope: 影响范围

        Returns:
            dict: {"status": "pending", "request_id": str, "message": str}
        """
        request_id = f"perm_{uuid.uuid4().hex[:8]}"
        req = _CapabilityRequest(
            request_id=request_id,
            capability_name=f"permission:{scope}",
            capability_type="permission",
            for_task=action,
            description=f"请求授权: {action} ({reason})",
            suggested_implementation="",
        )

        async with self._lock:
            self._pending_requests[request_id] = req

        logger.info(
            "权限请求已创建: [%s] %s", request_id, action,
        )

        return {
            "status": "pending",
            "request_id": request_id,
            "message": f"已发起权限请求 [{request_id}]，等待用户授权。",
        }

    # ----------------------------------------------------------------
    # 外部侧：查询与回应
    # ----------------------------------------------------------------

    async def get_pending_state(self, request_id: str) -> CapabilityRequestState | None:
        """
        获取待处理请求的状态对象（供外部 yield 使用）

        Args:
            request_id: 请求 ID

        Returns:
            CapabilityRequestState | None
        """
        async with self._lock:
            req = self._pending_requests.get(request_id)
            if req is None:
                return None
            return CapabilityRequestState(
                missing_capability=req.capability_name,
                capability_type=req.capability_type,
                for_task=req.for_task,
                description=req.description,
                suggested_implementation=req.suggested_implementation,
                request_id=req.request_id,
                status=req.status,
            )

    def get_pending_list(self) -> list[CapabilityRequestState]:
        """
        获取所有待处理请求列表（同步，用于外部轮询）

        Returns:
            list[CapabilityRequestState]
        """
        states = []
        for req in self._pending_requests.values():
            if req.status == "pending":
                states.append(CapabilityRequestState(
                    missing_capability=req.capability_name,
                    capability_type=req.capability_type,
                    for_task=req.for_task,
                    description=req.description,
                    suggested_implementation=req.suggested_implementation,
                    request_id=req.request_id,
                    status=req.status,
                ))
        return states

    async def submit_response(
        self,
        request_id: str,
        approved: bool,
        payload: Any = None,
    ) -> bool:
        """
        提交用户对请求的回应

        当外部调用者（用户/系统）处理完请求后，
        调用此方法通知桥接器以唤醒等待中的 Agent。

        Args:
            request_id: 请求 ID
            approved: 是否批准
            payload: 附加信息（注册的工具 handler、Skill 路径等）

        Returns:
            bool: 回应成功返回 True（请求不存在返回 False）
        """
        async with self._lock:
            if request_id not in self._pending_requests:
                logger.warning("回应失败: 请求 %s 不存在", request_id)
                return False
            req = self._pending_requests[request_id]
            req.status = "approved" if approved else "denied"
            req.response_payload = payload
            # 设置事件唤醒等待者
            if req.event is not None:
                req.event.set()
            logger.info(
                "请求 %s 已回应: %s", request_id, req.status,
            )
        return True

    async def wait_for_response(self, request_id: str, timeout: float = 300) -> str:
        """
        等待请求被回应（Agent 侧阻塞等待）

        Args:
            request_id: 请求 ID
            timeout: 超时秒数

        Returns:
            str: 回应状态（approved / denied / timeout）

        Raises:
            TimeoutError: 超时未回应
        """
        async with self._lock:
            req = self._pending_requests.get(request_id)
            if req is None:
                return "denied"
            if req.status != "pending":
                return req.status
            if req.event is None:
                req.event = asyncio.Event()

        try:
            async with self._lock:
                ev = req.event
            await asyncio.wait_for(ev.wait(), timeout=timeout)
            async with self._lock:
                return req.status
        except asyncio.TimeoutError:
            logger.warning("请求 %s 等待超时", request_id)
            async with self._lock:
                req.status = "timeout"
            return "timeout"

    def is_resolved(self, request_id: str) -> bool:
        """
        检查请求是否已被回应（非阻塞）

        Args:
            request_id: 请求 ID

        Returns:
            bool: 已回应返回 True
        """
        req = self._pending_requests.get(request_id)
        if req is None:
            return True
        return req.status != "pending"

    def get_response_status(self, request_id: str) -> str:
        """
        获取请求的回应状态

        Args:
            request_id: 请求 ID

        Returns:
            str: pending / approved / denied / timeout / unknown
        """
        req = self._pending_requests.get(request_id)
        if req is None:
            return "unknown"
        return req.status

    # ----------------------------------------------------------------
    # 工具创建
    # ----------------------------------------------------------------

    def create_request_capability_tool(self) -> dict:
        """
        创建 request_capability 工具定义

        Returns:
            dict: {schema, handler}
        """
        schema = dict(REQUEST_CAPABILITY_TOOL_SCHEMA)
        bridge = self

        async def handler(
            capability_name: str,
            capability_type: str = "tool",
            for_task: str = "",
            description: str = "",
            suggested_implementation: str = "",
            **kwargs: str,
        ) -> str:
            result = await bridge.handle_request(
                capability_name=capability_name,
                capability_type=capability_type,
                for_task=for_task,
                description=description,
                suggested_implementation=suggested_implementation,
            )
            return result["message"]

        return {"schema": schema, "handler": handler, "is_async": True}

    def create_request_permission_tool(self) -> dict:
        """
        创建 request_permission 工具定义

        Returns:
            dict: {schema, handler}
        """
        schema = dict(REQUEST_PERMISSION_TOOL_SCHEMA)
        bridge = self

        async def handler(
            action: str,
            reason: str = "",
            scope: str = "",
        ) -> str:
            result = await bridge.handle_permission_request(
                action=action,
                reason=reason,
                scope=scope,
            )
            return result["message"]

        return {"schema": schema, "handler": handler, "is_async": True}


# ----------------------------------------------------------------
# 内部数据结构
# ----------------------------------------------------------------

class _CapabilityRequest:
    """内部能力请求记录"""

    def __init__(
        self,
        request_id: str,
        capability_name: str,
        capability_type: str = "tool",
        for_task: str = "",
        description: str = "",
        suggested_implementation: str = "",
    ):
        self.request_id = request_id
        self.capability_name = capability_name
        self.capability_type = capability_type
        self.for_task = for_task
        self.description = description
        self.suggested_implementation = suggested_implementation
        self.status: str = "pending"
        self.response_payload: Any = None
        self.event: asyncio.Event | None = None
