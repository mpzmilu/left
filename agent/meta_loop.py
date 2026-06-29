"""
元认知 Agent 循环
===============
在现有 AgentLoop 的 Think→Act→Observe 外层包裹三个额外阶段：

Phase 1: PLAN     — 分析任务 → 制定计划 → 自我约束
Phase 2: EXECUTE  — 标准 ReAct 循环（复用 AgentLoop）
Phase 3: REFLECT  — 总结经验 → 提取 Skill → 写入记忆

设计原则：包裹模式——不修改 AgentLoop 内核。
所有新组件可通过参数注入，可增量启用。
"""

import logging
from typing import Any, AsyncGenerator

from agent.types import (
    AgentState,
    FinalState,
    ErrorState,
    PlanningState,
    ConstrainingState,
    CapabilityRequestState,
    ReflectingState,
)
from agent.llm import BaseLLM
from agent.loop import AgentLoop
from agent.self_model import SelfModel
from agent.constraint import ConstraintEngine

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 计划阶段提示词
# ----------------------------------------------------------------

PLANNING_PROMPT = """
## 任务分析

请分析以下任务，并制定执行计划。

### 任务
{task}

### 自身能力
{capabilities}

### 分析要求
请从以下维度分析并输出 JSON：

1. **任务理解**: 这个任务的核心目标是什么？
2. **子目标拆分**: 可以拆分为哪些步骤？
3. **能力匹配**: 当前能力是否足够？缺少什么？
4. **风险评估**: 有什么风险或需要注意的地方？
5. **执行计划**: 请给出具体的执行步骤。

### 输出格式
```json
{{
    "understanding": "对任务的理解",
    "sub_goals": ["步骤1", "步骤2"],
    "capability_gaps": [],
    "risks": [],
    "plan": "具体的执行计划描述"
}}
```
"""


# ----------------------------------------------------------------
# MetaAgentLoop
# ----------------------------------------------------------------

class MetaAgentLoop:
    """
    元认知 Agent 循环。

    在现有 AgentLoop 外圈包裹 Plan→Execute→Reflect 三个阶段。

    Usage:
        meta_loop = MetaAgentLoop(
            llm=my_llm,
            tools=[...],
            registry=my_registry,
            memory_provider=my_memory,
            skill_loader=my_skill_loader,
        )
        async for state in meta_loop.run("部署 MySQL"):
            if state.type == "planning":
                print(f"计划: {state.plan}")
            elif state.type == "final":
                print(f"完成: {state.content}")
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: list[Any] | None = None,
        registry: Any | None = None,
        memory_provider: Any | None = None,
        skill_loader: Any | None = None,
        dispatcher: Any | None = None,
        budget: Any | None = None,
        compressor: Any | None = None,
        max_iterations: int = 90,
        enable_planning: bool = True,
        enable_constraints: bool = True,
        enable_reflection: bool = True,
        skills_dir: str = "skills",

        # ----- 可注入的元认知组件（避免 entry.py 重复创建） -----
        capability_bridge: Any | None = None,
        constraint_engine: Any | None = None,
        skill_bootstrapper: Any | None = None,
    ):
        """
        初始化元认知循环

        Args:
            llm: LLM 接口实例
            tools: 可用工具列表
            registry: ToolRegistry 实例
            memory_provider: FileMemoryProvider 实例
            skill_loader: SkillLoader 实例
            dispatcher: ToolDispatcher 实例
            budget: IterationBudget 实例
            compressor: ContextCompressor 实例
            max_iterations: 最大迭代次数
            enable_planning: 是否启用计划阶段
            enable_constraints: 是否启用自我约束阶段
            enable_reflection: 是否启用反思阶段
            skills_dir: Skill 存放目录
        """
        self.llm = llm
        self.max_iterations = max_iterations
        self.compressor = compressor

        # ----- 可选组件的标志 -----
        self.enable_planning = enable_planning
        self.enable_constraints = enable_constraints
        self.enable_reflection = enable_reflection

        # ----- 元认知组件 -----
        # SelfModel（需要 registry）
        self.self_model = SelfModel(registry=registry)
        if registry:
            self.self_model.config = {
                "max_iterations": max_iterations,
                "tools_count": registry.count,
            }

        # 约束引擎（连接 SelfModel）—— 优先使用注入实例
        if constraint_engine is not None:
            self.constraint_engine = constraint_engine
        else:
            self.constraint_engine = ConstraintEngine(self_model=self.self_model)

        # 反思和 Skill 自举—— 优先使用注入实例
        self.skill_bootstrapper: Any = skill_bootstrapper
        self.reflection_engine: Any = None
        if enable_reflection:
            from agent.reflection import ReflectionEngine
            self.reflection_engine = ReflectionEngine(
                llm=llm,
                memory_provider=memory_provider,
            )
            if self.skill_bootstrapper is None:
                from agent.skill_bootstrapper import SkillBootstrapper
                self.skill_bootstrapper = SkillBootstrapper(skills_dir=skills_dir)

        # 能力桥梁—— 优先使用注入实例
        if capability_bridge is not None:
            self.capability_bridge = capability_bridge
        else:
            from agent.capability_bridge import CapabilityBridge
            self.capability_bridge = CapabilityBridge()
        # 将能力桥梁的工具注册到 dispatcher
        self._bridge_tools: list[dict] = []
        self._constraint_tools: list[dict] = []

        # 更新 SelfModel 的 Skill 清单
        if skill_loader:
            skills = skill_loader.scan_skills()
            self.self_model.update_skills([
                {"name": s.name, "description": s.description, "summary": s.summary}
                for s in skills
            ])

        # ----- 构建内部 AgentLoop -----
        # 收集所有额外工具注册到 dispatcher
        self._extra_tool_registry: Any = None

        # 如果有 registry 但没传 dispatcher，自己创建一个
        if registry and not dispatcher:
            from tools.dispatcher import ToolDispatcher
            dispatcher = ToolDispatcher(registry=registry)

        # 在 dispatcher 的 registry 中注册元认知工具
        if dispatcher:
            reg = getattr(dispatcher, 'registry', None) or registry
            if reg:
                self._register_meta_tools(reg)

        self.inner_loop = AgentLoop(
            llm=llm,
            tools=tools,
            max_iterations=max_iterations,
            memory_provider=memory_provider,
            dispatcher=dispatcher,
            budget=budget,
            compressor=compressor,
            capability_bridge=self.capability_bridge,
        )

        # 注册 list_capabilities 工具到 inner_loop 的 tool_registry
        self._register_list_capabilities_tool()

    def _register_meta_tools(self, registry: Any) -> None:
        """
        在 dispatcher 注册表中注册元认知工具

        Args:
            registry: ToolRegistry 实例
        """
        # 能力请求工具
        cap_tool = self.capability_bridge.create_request_capability_tool()
        perm_tool = self.capability_bridge.create_request_permission_tool()

        for tool_def in [cap_tool, perm_tool]:
            try:
                registry.register(
                    name=tool_def["schema"]["function"]["name"],
                    handler=tool_def["handler"],
                    schema=tool_def["schema"]["function"]["parameters"],
                    description=tool_def["schema"]["function"]["description"],
                    is_async=tool_def.get("is_async", True),
                    toolset="meta",
                )
                self._bridge_tools.append(tool_def)
            except ValueError:
                pass  # 已注册

        # 约束工具
        set_tool = self.constraint_engine.create_set_constraint_tool()
        check_tool = self.constraint_engine.create_check_constraint_tool()

        for tool_def in [set_tool, check_tool]:
            try:
                registry.register(
                    name=tool_def["schema"]["function"]["name"],
                    handler=tool_def["handler"],
                    schema=tool_def["schema"]["function"]["parameters"],
                    description=tool_def["schema"]["function"]["description"],
                    is_async=tool_def.get("is_async", True),
                    toolset="meta",
                )
                self._constraint_tools.append(tool_def)
            except ValueError:
                pass

        # learn_skill 工具
        if self.skill_bootstrapper:
            skill_tool = self.skill_bootstrapper.create_learn_skill_tool()
            try:
                registry.register(
                    name=skill_tool["schema"]["function"]["name"],
                    handler=skill_tool["handler"],
                    schema=skill_tool["schema"]["function"]["parameters"],
                    description=skill_tool["schema"]["function"]["description"],
                    is_async=skill_tool.get("is_async", True),
                    toolset="meta",
                )
            except ValueError:
                pass

    def _register_list_capabilities_tool(self) -> None:
        """注册 list_capabilities 工具到 inner_loop"""
        try:
            tool = type("ListCapsTool", (), {
                "name": "list_capabilities",
                "description": "列出当前所有可用能力和资源",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filter": {
                            "type": "string",
                            "enum": ["all", "tools", "skills", "constraints", "config"],
                        }
                    },
                },
                "to_openai_tool": lambda self: {
                    "type": "function",
                    "function": {
                        "name": self.name,
                        "description": self.description,
                        "parameters": self.parameters,
                    },
                },
                "execute": lambda **kw: self.self_model.handle_list_capabilities(
                    kw.get("filter", "all"),
                ),
            })()
            self.inner_loop.tool_registry["list_capabilities"] = tool
        except Exception as e:
            logger.warning("注册 list_capabilities 工具失败: %s", e)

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
        元认知主循环

        按 Plan → Execute → Reflect 三阶段执行。

        Args:
            user_input: 用户输入
            system_prompt: 系统提示词

        Yields:
            PlanningState: 计划阶段
            ConstrainingState: 约束阶段
            CapabilityRequestState: 能力请求（执行中）
            ThinkingState/ToolCallState/ToolResultState: 执行阶段
            FinalState: 最终结果
            ReflectingState: 反思阶段
            ErrorState: 错误
        """
        execution_result = ""
        final_content = ""

        # ---- 提前构建系统提示词（供规划/约束/执行三阶段共享） ----
        enhanced_system = system_prompt
        if enhanced_system is None:
            enhanced_system = ""
        enhanced_system += (
            "\n\n## 自我认知\n"
            "你可以调用 list_capabilities 查看自身能力清单。\n"
            "如果缺少完成当前任务所需的能力，使用 request_capability 提出请求。\n"
            "在执行敏感操作前，可以使用 set_constraint 设定自我约束。\n"
            "任务完成后，使用 learn_skill 沉淀可复用的经验。\n"
        )

        # ============================================================
        # Phase 1: PLAN
        # ============================================================
        if self.enable_planning:
            plan_state = await self._do_planning(user_input, system_prompt=enhanced_system)
            yield plan_state

            # 自我约束
            if self.enable_constraints and self.constraint_engine:
                constraint_state = await self._do_constraining(user_input, system_prompt=enhanced_system)
                if constraint_state.constraints:
                    yield constraint_state

        # ============================================================
        # Phase 2: EXECUTE
        # ============================================================
        logger.debug("MetaLoop: 进入执行阶段")

        async for state in self.inner_loop.run(user_input, system_prompt=enhanced_system, existing_messages=existing_messages):
            # 透传所有能力请求状态
            if isinstance(state, CapabilityRequestState):
                yield state
            elif isinstance(state, FinalState):
                final_content = state.content
                execution_result = state.content
                # 暂存 FinalState 等反思结束后再 yield
            elif isinstance(state, ErrorState):
                execution_result = f"错误: {state.error}"
                yield state
            else:
                yield state

        # ============================================================
        # Phase 3: REFLECT
        # ============================================================
        if self.enable_reflection and self.reflection_engine:
            # 传入 inner_loop 的完整消息历史（而非空列表）
            conversation_messages = getattr(self.inner_loop, '_messages', [])
            reflect_state = await self._do_reflection(
                task=user_input,
                result=execution_result,
                messages=conversation_messages,
            )
            yield reflect_state

            # 如果反思建议了 Skill（非 LLM 模式不产生建议，但这里作为扩展点）
            if reflect_state.skills_created:
                logger.info("反思阶段创建了 Skill: %s", reflect_state.skills_created)

        # 最后 yield 原始结果
        yield FinalState(
            content=final_content or execution_result,
            iteration=self.max_iterations,
        )

    # ----------------------------------------------------------------
    # 阶段方法
    # ----------------------------------------------------------------

    async def _do_planning(self, task: str, system_prompt: str = "") -> PlanningState:
        """
        执行计划阶段：分析任务、制定计划

        Args:
            task: 用户输入的任务
            system_prompt: 系统提示词（含自我认知/能力清单）

        Returns:
            PlanningState: 计划状态
        """
        capabilities = self.self_model.get_capability_summary()
        prompt = PLANNING_PROMPT.format(task=task, capabilities=capabilities)

        plan_text = ""
        sub_goals: list[str] = []

        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            response = await self.llm(messages=messages)
            content = response.content or ""
            plan_text = content[:500]

            # 尝试从 JSON 输出中解析结构化计划
            import json
            import re

            json_match = re.search(r"```(?:json)?\s*\n?({.*?})\s*\n?```", content, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group(1))
                    sub_goals = data.get("sub_goals", [])
                    if data.get("plan"):
                        plan_text = data["plan"]
                except json.JSONDecodeError:
                    pass

        except Exception as e:
            logger.warning("计划阶段 LLM 调用失败: %s", e)
            plan_text = f"计划生成失败: {e}"

        return PlanningState(
            plan=plan_text[:1000],
            sub_goals=sub_goals,
        )

    async def _do_constraining(self, task: str, system_prompt: str = "") -> ConstrainingState:
        """
        执行约束阶段：自我约束分析

        Args:
            task: 任务描述
            system_prompt: 系统提示词（含自我认知/能力清单）

        Returns:
            ConstrainingState: 约束状态
        """
        try:
            capabilities = self.self_model.get_capability_summary()
            prompt = self.constraint_engine.build_constraint_prompt(task, capabilities)

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            response = await self.llm(messages=messages)
            content = response.content or ""

            constraints = self.constraint_engine.parse_constraints(content)

            # 将约束同步到 SelfModel
            if self.self_model:
                for c in constraints:
                    self.self_model.set_constraint(
                        scope=c.get("scope", "general"),
                        rule=c.get("rule", ""),
                        reason=c.get("reason", ""),
                    )

            return ConstrainingState(constraints=constraints)

        except Exception as e:
            logger.warning("约束阶段 LLM 调用失败: %s", e)
            return ConstrainingState(constraints=[])

    async def _do_reflection(self, task: str, result: str, messages: list[dict] | None = None) -> ReflectingState:
        """
        执行反思阶段

        Args:
            task: 原始任务
            result: 执行结果
            messages: 完整的对话消息历史

        Returns:
            ReflectingState: 反思状态
        """
        if not self.reflection_engine:
            return ReflectingState(reflection="反思引擎未启用")

        try:
            return await self.reflection_engine.reflect(
                task=task,
                messages=messages or [],
                final_result=result,
            )
        except Exception as e:
            logger.warning("反思阶段失败: %s", e)
            return ReflectingState(reflection=f"反思失败: {e}")
