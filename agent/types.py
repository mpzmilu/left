"""
Agent Loop 中间状态类型定义
==========================
定义 ReAct 循环 yield 的所有状态类型，包括：
- ThinkingState: 正在调用 LLM 思考
- ToolCallState: 正在执行工具调用
- ToolResultState: 工具执行结果返回
- FinalState: 最终回复
- ErrorState: 错误状态
"""

from dataclasses import dataclass, field
from typing import Union


@dataclass
class ThinkingState:
    """正在调用 LLM 思考中"""
    type: str = "thinking"
    content: str | None = None
    iteration: int = 0


@dataclass
class ToolCallState:
    """正在执行工具调用"""
    type: str = "tool_call"
    tool_name: str = ""
    tool_args: dict | str = ""
    tool_call_id: str = ""
    iteration: int = 0


@dataclass
class ToolResultState:
    """工具执行结果返回（Observe 阶段）"""
    type: str = "tool_result"
    tool_name: str = ""
    result: str = ""
    tool_call_id: str = ""
    iteration: int = 0
    partial: bool = False
    """是否为流式中间结果。True 表示这是工具的部分输出，后续还有更多。"""


@dataclass
class FinalState:
    """最终回复"""
    type: str = "final"
    content: str = ""
    iteration: int = 0


@dataclass
class ErrorState:
    """错误状态"""
    type: str = "error"
    error: str = ""
    iteration: int = 0
    recoverable: bool = True


# ----------------------------------------------------------------
# 元认知状态类型（Phase 1+）
# ----------------------------------------------------------------

@dataclass
class PlanningState:
    """
    Agent 正在分析任务、制定计划

    在 MetaAgentLoop 的 Plan 阶段生成。
    """
    type: str = "planning"
    plan: str = ""
    """执行计划文本描述"""
    sub_goals: list[str] = field(default_factory=list)
    """拆解的子目标列表"""
    iteration: int = 0


@dataclass
class CapabilityRequestState:
    """
    Agent 请求缺失的能力

    通过 request_capability 工具触发，
    等待外部（用户/系统）回应。
    """
    type: str = "capability_request"
    missing_capability: str = ""
    """缺失的能力名称"""
    capability_type: str = "tool"
    """能力类型: tool / skill / permission"""
    for_task: str = ""
    """为了完成什么任务需要该能力"""
    description: str = ""
    """能力描述"""
    suggested_implementation: str = ""
    """建议的实现方式"""
    request_id: str = ""
    """请求唯一 ID"""
    status: str = "pending"
    """状态: pending / approved / denied / provided"""
    iteration: int = 0


@dataclass
class ConstrainingState:
    """
    Agent 正在做自我约束分析

    constraints 是 Agent 对自己设定的行为边界声明。
    """
    type: str = "constraining"
    constraints: list[dict] = field(default_factory=list)
    """每条: {"scope": str, "rule": str, "reason": str}"""
    iteration: int = 0


@dataclass
class ReflectingState:
    """
    Agent 正在反思和总结

    在任务完成后自动触发，总结经验教训并可能创建 Skill。
    """
    type: str = "reflecting"
    reflection: str = ""
    """反思全文"""
    lessons: list[str] = field(default_factory=list)
    """提取的经验教训列表"""
    skills_created: list[str] = field(default_factory=list)
    """新创建的 Skill 名称列表"""
    iteration: int = 0


# Union 类型，方便类型检查
AgentState = Union[
    ThinkingState,
    ToolCallState,
    ToolResultState,
    FinalState,
    ErrorState,
    PlanningState,
    CapabilityRequestState,
    ConstrainingState,
    ReflectingState,
]
