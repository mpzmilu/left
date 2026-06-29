"""
元认知状态类型
=============
扩展 AgentState 类型体系——所有状态定义已移至 agent/types.py。
此文件仅为向后兼容提供 MetaAgentState Union 和便捷重导出。

状态包括：
- PlanningState: 任务分析与计划制定
- CapabilityRequestState: 能力缺失诊断与请求
- ConstrainingState: 自我约束声明
- ReflectingState: 反思与经验总结

这些状态被 MetaAgentLoop 用于包裹 AgentLoop 的标准 ReAct 循环，
形成 Plan → Constrain → Execute → Reflect 的元认知模式。
"""

from typing import Union

# 所有状态类型已定义在 agent/types.py 中
from agent.types import (
    ThinkingState,
    ToolCallState,
    ToolResultState,
    FinalState,
    ErrorState,
    PlanningState,
    CapabilityRequestState,
    ConstrainingState,
    ReflectingState,
)

# 重导出
__all__ = [
    "PlanningState",
    "CapabilityRequestState",
    "ConstrainingState",
    "ReflectingState",
    "MetaAgentState",
]

# 扩展的 AgentState Union
MetaAgentState = Union[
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
