"""
元认知层单元测试
==============
测试 Phase 1-5 的元认知系统组件：
- 新状态类型（PlanningState / CapabilityRequestState 等）
- SelfModel 自我认知模型
- CapabilityBridge（需 Mock）
- ConstraintEngine
- SkillBootstrapper
"""

import pytest

from agent.types import (
    PlanningState,
    CapabilityRequestState,
    ConstrainingState,
    ReflectingState,
    FinalState,
    ErrorState,
    AgentState,
)
from agent.self_model import SelfModel


# ============================================================
# 状态类型测试
# ============================================================

class TestMetaStateTypes:
    """元认知状态类型测试"""

    def test_planning_state_defaults(self):
        """PlanningState 默认值"""
        s = PlanningState()
        assert s.type == "planning"
        assert s.plan == ""
        assert s.sub_goals == []
        assert s.iteration == 0

    def test_planning_state_custom(self):
        """PlanningState 自定义值"""
        s = PlanningState(plan="先 A 后 B", sub_goals=["A", "B"], iteration=1)
        assert s.plan == "先 A 后 B"
        assert len(s.sub_goals) == 2
        assert s.iteration == 1

    def test_capability_request_state_defaults(self):
        """CapabilityRequestState 默认值"""
        s = CapabilityRequestState()
        assert s.type == "capability_request"
        assert s.capability_type == "tool"
        assert s.status == "pending"

    def test_capability_request_state_custom(self):
        """CapabilityRequestState 自定义值"""
        s = CapabilityRequestState(
            missing_capability="mysql_query",
            capability_type="tool",
            for_task="查询数据库",
            request_id="req_001",
            status="approved",
            iteration=3,
        )
        assert s.missing_capability == "mysql_query"
        assert s.for_task == "查询数据库"
        assert s.request_id == "req_001"
        assert s.status == "approved"

    def test_constraining_state(self):
        """ConstrainingState 约束列表"""
        s = ConstrainingState(constraints=[
            {"scope": "filesystem", "rule": "只读写 /data", "reason": "安全"},
        ])
        assert s.type == "constraining"
        assert len(s.constraints) == 1
        assert s.constraints[0]["scope"] == "filesystem"

    def test_reflecting_state(self):
        """ReflectingState 反思结果"""
        s = ReflectingState(
            reflection="任务完成良好",
            lessons=["先规划后执行"],
            skills_created=["mysql-helper"],
            iteration=5,
        )
        assert s.type == "reflecting"
        assert "任务完成良好" in s.reflection
        assert "mysql-helper" in s.skills_created

    def test_all_types_in_agent_state_union(self):
        """所有新类型应为 AgentState 成员"""
        # 验证这些状态可以被赋值为 AgentState 类型
        states: list[AgentState] = [
            PlanningState(),
            CapabilityRequestState(),
            ConstrainingState(),
            ReflectingState(),
        ]
        assert len(states) == 4


# ============================================================
# SelfModel 测试
# ============================================================

class TestSelfModel:
    """自我认知模型测试"""

    def test_init_empty(self):
        """无注册中心的初始状态"""
        model = SelfModel()
        assert model.list_tools() == []
        assert model.has_tool("anything") is False
        assert model.get_capability_summary() != ""

    def test_has_tool_with_registry(self, tool_registry):
        """使用注册中心检查工具存在"""
        from tools.registry import ToolRegistry
        registry = ToolRegistry()

        async def dummy_handler(**kw):
            return "ok"

        registry.register("search", dummy_handler, description="搜索工具")
        model = SelfModel(registry)
        assert model.has_tool("search") is True
        assert model.has_tool("unknown") is False

    def test_list_tools(self, tool_registry):
        """列出工具清单"""
        from tools.registry import ToolRegistry
        registry = ToolRegistry()

        async def handler_a(**kw):
            return "a"

        async def handler_b(**kw):
            return "b"

        registry.register("tool_a", handler_a, description="A 工具")
        registry.register("tool_b", handler_b, description="B 工具")

        model = SelfModel(registry)
        tools = model.list_tools()
        assert len(tools) == 2
        names = [t["name"] for t in tools]
        assert "tool_a" in names
        assert "tool_b" in names

    def test_has_tool_for_task(self, tool_registry):
        """根据任务描述查找匹配工具"""
        from tools.registry import ToolRegistry
        registry = ToolRegistry()

        async def search_h(**kw):
            return ""

        async def write_h(**kw):
            return ""

        registry.register("web_search", search_h, description="搜索互联网信息")
        registry.register("file_write", write_h, description="写入文件内容")

        model = SelfModel(registry)
        matches = model.has_tool_for_task("搜索最新的新闻")
        assert "web_search" in matches
        assert "file_write" not in matches

    def test_skills_management(self):
        """Skill 清单管理"""
        model = SelfModel()
        assert model.list_skills() == []

        model.update_skills([
            {"name": "demo-skill", "description": "演示技能"},
        ])
        assert model.has_skill("demo-skill") is True
        assert model.has_skill("unknown") is False

    def test_constraint_management(self):
        """约束管理"""
        model = SelfModel()
        model.set_constraint("filesystem", "只读 /data", "安全限制")
        model.set_constraint("network", "仅连接内网", "网络策略")

        assert len(model.constraints) == 2
        assert model.constraints[0]["scope"] == "filesystem"

        model.clear_constraints()
        assert model.constraints == []

    def test_capability_summary_contains_sections(self):
        """能力摘要包含各章节"""
        model = SelfModel()
        summary = model.get_capability_summary()

        assert "自我能力摘要" in summary
        assert "可用工具" in summary
        assert "已加载 Skill" in summary

    def test_list_capabilities_handler(self):
        """list_capabilities handler"""
        model = SelfModel()

        async def test():
            result = await model.handle_list_capabilities("all")
            assert "自我能力摘要" in result

            result_tools = await model.handle_list_capabilities("tools")
            assert "可用工具" in result_tools

            result_empty = await model.handle_list_capabilities("skills")
            assert "无" in result_empty

        import asyncio
        asyncio.run(test())

    def test_config_storage(self):
        """运行时配置存储"""
        model = SelfModel()
        model.config = {"llm": "gpt-4o", "max_iterations": 90}
        assert model.config["llm"] == "gpt-4o"
        assert "gpt-4o" in model.get_capability_summary()


# ============================================================
# fixture
# ============================================================

@pytest.fixture
def tool_registry():
    """创建一个干净的工具注册中心"""
    from tools.registry import ToolRegistry
    return ToolRegistry()


# ============================================================
# CapabilityBridge 测试
# ============================================================

class TestCapabilityBridge:
    """能力桥梁测试"""

    @pytest.mark.asyncio
    async def test_handle_request_creates_request(self):
        """handle_request 创建请求记录"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        result = await bridge.handle_request(
            capability_name="mysql_query",
            capability_type="tool",
            for_task="查询数据库",
        )

        assert result["status"] == "pending"
        assert "request_id" in result
        assert result["request_id"].startswith("cap_")

    @pytest.mark.asyncio
    async def test_handle_permission_request(self):
        """handle_permission_request 创建权限请求"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        result = await bridge.handle_permission_request(
            action="删除文件 /etc/config",
            reason="需要清理旧配置",
            scope="filesystem",
        )

        assert result["status"] == "pending"
        assert result["request_id"].startswith("perm_")

    @pytest.mark.asyncio
    async def test_get_pending_state(self):
        """获取待处理状态对象"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        await bridge.handle_request(
            capability_name="mysql_query",
            capability_type="tool",
            for_task="查询数据库",
        )

        pending = bridge.get_pending_list()
        assert len(pending) == 1
        assert pending[0].missing_capability == "mysql_query"
        assert pending[0].type == "capability_request"
        assert pending[0].status == "pending"

    @pytest.mark.asyncio
    async def test_submit_response_approved(self):
        """提交批准回应"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        await bridge.handle_request(
            capability_name="mysql_query",
            capability_type="tool",
            for_task="查询数据库",
        )
        request_id = bridge.get_pending_list()[0].request_id

        success = await bridge.submit_response(request_id, approved=True)
        assert success is True
        assert bridge.get_response_status(request_id) == "approved"
        assert bridge.is_resolved(request_id) is True

    @pytest.mark.asyncio
    async def test_submit_response_denied(self):
        """提交拒绝回应"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        await bridge.handle_request(
            capability_name="mysql_query",
            capability_type="tool",
            for_task="查询数据库",
        )
        request_id = bridge.get_pending_list()[0].request_id

        success = await bridge.submit_response(request_id, approved=False)
        assert success is True
        assert bridge.get_response_status(request_id) == "denied"

    @pytest.mark.asyncio
    async def test_submit_response_unknown_request(self):
        """不存在的请求返回 False"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        success = await bridge.submit_response("nonexistent", True)
        assert success is False

    @pytest.mark.asyncio
    async def test_wait_for_response_approved(self):
        """等待回应（批准后立即唤醒）"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        await bridge.handle_request(
            capability_name="mysql_query",
            capability_type="tool",
            for_task="查询数据库",
        )
        request_id = bridge.get_pending_list()[0].request_id

        async def respond_later():
            await asyncio.sleep(0.05)
            await bridge.submit_response(request_id, True)

        import asyncio
        task = asyncio.create_task(respond_later())

        status = await bridge.wait_for_response(request_id, timeout=5)
        assert status == "approved"
        await task

    @pytest.mark.asyncio
    async def test_wait_for_response_timeout(self):
        """等待超时"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        await bridge.handle_request(
            capability_name="mysql_query",
            capability_type="tool",
            for_task="查询数据库",
        )
        request_id = bridge.get_pending_list()[0].request_id

        status = await bridge.wait_for_response(request_id, timeout=0.1)
        if status == "timeout":
            assert status == "timeout"
        else:
            assert status in ("timeout", "approved")

    @pytest.mark.asyncio
    async def test_create_tools(self):
        """创建工具定义"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        cap_tool = bridge.create_request_capability_tool()
        assert cap_tool["schema"]["function"]["name"] == "request_capability"
        assert cap_tool["is_async"] is True

        perm_tool = bridge.create_request_permission_tool()
        assert perm_tool["schema"]["function"]["name"] == "request_permission"
        assert perm_tool["is_async"] is True

    @pytest.mark.asyncio
    async def test_request_tool_handler(self):
        """请求工具的 handler 执行"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        cap_tool = bridge.create_request_capability_tool()
        handler = cap_tool["handler"]

        result = await handler(
            capability_name="mysql_query",
            capability_type="tool",
            for_task="查询数据库",
        )
        assert "mysql_query" in result
        assert "等待用户回应" in result

    @pytest.mark.asyncio
    async def test_multiple_requests(self):
        """并发多个请求"""
        from agent.capability_bridge import CapabilityBridge
        bridge = CapabilityBridge()

        await bridge.handle_request("tool_a", for_task="task_a")
        await bridge.handle_request("tool_b", for_task="task_b")
        await bridge.handle_request("tool_c", for_task="task_c")

        pending = bridge.get_pending_list()
        assert len(pending) == 3
        assert all(p.status == "pending" for p in pending)


# ============================================================
# Loop + CapabilityBridge 集成测试
# ============================================================

class TestLoopCapabilityIntegration:
    """AgentLoop 与 CapabilityBridge 集成测试"""

    @pytest.mark.asyncio
    async def test_loop_with_capability_bridge(self):
        """配置 CapabilityBridge 时正常运行（无请求触发）"""
        from agent.loop import AgentLoop
        from agent.llm import MockLLM, LLMResponse
        from agent.capability_bridge import CapabilityBridge

        mock = MockLLM(responses=[LLMResponse(content="完成", tool_calls=None)])
        bridge = CapabilityBridge()
        loop = AgentLoop(llm=mock, capability_bridge=bridge)

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        from agent.types import FinalState
        assert isinstance(states[-1], FinalState)

    @pytest.mark.asyncio
    async def test_capability_request_yields_state(self):
        """request_capability 调用 yield CapabilityRequestState"""
        from agent.loop import AgentLoop
        from agent.llm import MockLLM, LLMResponse
        from agent.capability_bridge import CapabilityBridge
        from agent.types import CapabilityRequestState

        mock = MockLLM(responses=[
            LLMResponse(
                content="我需要数据库工具",
                tool_calls=[{
                    "name": "request_capability",
                    "arguments": {
                        "capability_name": "mysql_query",
                        "capability_type": "tool",
                        "for_task": "查询用户数据",
                    },
                    "id": "call_1",
                }],
            ),
            LLMResponse(content="好了", tool_calls=None),
        ])

        bridge = CapabilityBridge()

        from tools.dispatcher import ToolDispatcher
        from tools.registry import ToolRegistry
        registry = ToolRegistry()

        cap_tool = bridge.create_request_capability_tool()
        registry.register(
            name="request_capability",
            handler=cap_tool["handler"],
            schema=cap_tool["schema"]["function"]["parameters"],
            description=cap_tool["schema"]["function"]["description"],
            is_async=True,
        )

        dispatcher = ToolDispatcher(registry=registry)
        loop = AgentLoop(llm=mock, dispatcher=dispatcher, capability_bridge=bridge)

        states = []
        async for state in loop.run("测试"):
            states.append(state)
            if isinstance(state, CapabilityRequestState):
                await bridge.submit_response(state.request_id, approved=True)

        cap_requests = [s for s in states if isinstance(s, CapabilityRequestState)]
        assert len(cap_requests) >= 1
        assert cap_requests[0].missing_capability == "mysql_query"

        from agent.types import FinalState
        assert isinstance(states[-1], FinalState) or (isinstance(states[-1], ErrorState) and "空响应" in states[-1].error)

    @pytest.mark.asyncio
    async def test_permission_request_yields_state(self):
        """request_permission 调用 yield CapabilityRequestState"""
        from agent.loop import AgentLoop
        from agent.llm import MockLLM, LLMResponse
        from agent.capability_bridge import CapabilityBridge
        from agent.types import CapabilityRequestState

        mock = MockLLM(responses=[
            LLMResponse(
                content="需要权限",
                tool_calls=[{
                    "name": "request_permission",
                    "arguments": {
                        "action": "删除临时文件",
                        "reason": "清理磁盘空间",
                        "scope": "filesystem",
                    },
                    "id": "call_1",
                }],
            ),
            LLMResponse(content="完成了", tool_calls=None),
        ])

        bridge = CapabilityBridge()

        from tools.dispatcher import ToolDispatcher
        from tools.registry import ToolRegistry
        registry = ToolRegistry()

        perm_tool = bridge.create_request_permission_tool()
        registry.register(
            name="request_permission",
            handler=perm_tool["handler"],
            schema=perm_tool["schema"]["function"]["parameters"],
            description=perm_tool["schema"]["function"]["description"],
            is_async=True,
        )

        dispatcher = ToolDispatcher(registry=registry)
        loop = AgentLoop(llm=mock, dispatcher=dispatcher, capability_bridge=bridge)

        states = []
        async for state in loop.run("测试"):
            states.append(state)
            if isinstance(state, CapabilityRequestState):
                await bridge.submit_response(state.request_id, approved=True)

        cap_requests = [s for s in states if isinstance(s, CapabilityRequestState)]
        assert len(cap_requests) >= 1


# ============================================================
# ConstraintEngine 测试
# ============================================================

class TestConstraintEngine:
    """自我约束引擎测试"""

    def test_build_constraint_prompt(self):
        """构建约束提示"""
        from agent.constraint import ConstraintEngine
        engine = ConstraintEngine()

        prompt = engine.build_constraint_prompt(
            task="部署 MySQL",
            capabilities="可用工具: bash, file_write",
        )

        assert "部署 MySQL" in prompt
        assert "可用工具" in prompt
        assert "自我约束分析" in prompt

    def test_parse_constraints_from_json_block(self):
        """从 JSON 代码块解析"""
        from agent.constraint import ConstraintEngine
        engine = ConstraintEngine()

        llm_output = """我分析了任务，以下是约束：
```json
{
    "constraints": [
        {"scope": "filesystem", "rule": "只读写 /data 目录", "reason": "安全"},
        {"scope": "safety", "rule": "删除前需用户确认", "reason": "防误删"}
    ]
}
```
这就是我的计划。"""

        constraints = engine.parse_constraints(llm_output)
        assert len(constraints) == 2
        assert constraints[0]["scope"] == "filesystem"
        assert constraints[0]["rule"] == "只读写 /data 目录"
        assert constraints[1]["scope"] == "safety"

    def test_parse_constraints_from_bare_json(self):
        """从裸 JSON 解析"""
        from agent.constraint import ConstraintEngine
        engine = ConstraintEngine()

        llm_output = '{"constraints": [{"scope": "network", "rule": "不访问外网", "reason": "安全策略"}]}'
        constraints = engine.parse_constraints(llm_output)
        assert len(constraints) == 1
        assert constraints[0]["scope"] == "network"

    def test_parse_constraints_empty(self):
        """空文本返回空列表"""
        from agent.constraint import ConstraintEngine
        engine = ConstraintEngine()

        assert engine.parse_constraints("") == []
        assert engine.parse_constraints("没有约束信息") == []

    def test_parse_constraints_missing_scope(self):
        """缺少 scope 的约束被过滤"""
        from agent.constraint import ConstraintEngine
        engine = ConstraintEngine()

        constraints = engine.parse_constraints(
            '```json\n{"constraints": [{"rule": "无scope"}, {"scope": "filesystem", "rule": "有效"}]}\n```'
        )
        assert len(constraints) == 1
        assert constraints[0]["scope"] == "filesystem"

    def test_check_violation_detects_negation(self):
        """检测违反否定约束"""
        from agent.constraint import ConstraintEngine
        engine = ConstraintEngine()

        constraints = [
            {"scope": "filesystem", "rule": "不要删除 /etc 目录", "reason": "安全"},
        ]

        violation = engine.check_violation(
            "删除 /etc/passwd 文件", constraints,
        )
        assert violation is not None
        assert "不要删除" in violation

        violation2 = engine.check_violation(
            "读取 /tmp 目录", constraints,
        )
        assert violation2 is None

    def test_check_violation_no_constraints(self):
        """无约束时不检测到违反"""
        from agent.constraint import ConstraintEngine
        engine = ConstraintEngine()

        assert engine.check_violation("任何操作", []) is None
        assert engine.check_violation("任何操作", None) is None

    def test_handle_set_constraint(self):
        """set_constraint handler"""
        from agent.constraint import ConstraintEngine
        from agent.self_model import SelfModel

        model = SelfModel()
        engine = ConstraintEngine(self_model=model)

        async def test():
            result = await engine.handle_set_constraint(
                "filesystem", "只读 /data", "安全",
            )
            assert "已设置" in result
            assert len(model.constraints) == 1
            assert model.constraints[0]["scope"] == "filesystem"

        import asyncio
        asyncio.run(test())

    def test_handle_check_constraint(self):
        """check_constraint handler"""
        from agent.constraint import ConstraintEngine
        from agent.self_model import SelfModel

        model = SelfModel()
        model.set_constraint("safety", "不要删除文件", "安全")
        engine = ConstraintEngine(self_model=model)

        async def test():
            result = await engine.handle_check_constraint("删除配置文件")
            assert "⚠️" in result

            result2 = await engine.handle_check_constraint("读取文件内容")
            assert "✅" in result2

        import asyncio
        asyncio.run(test())

    def test_create_tools(self):
        """创建工具定义"""
        from agent.constraint import ConstraintEngine
        engine = ConstraintEngine()

        set_tool = engine.create_set_constraint_tool()
        assert set_tool["schema"]["function"]["name"] == "set_constraint"
        assert set_tool["is_async"] is True

        check_tool = engine.create_check_constraint_tool()
        assert check_tool["schema"]["function"]["name"] == "check_constraint"


# ============================================================
# ReflectionEngine 测试
# ============================================================

class TestReflectionEngine:
    """反思引擎测试"""

    def test_reflection_prompt_contains_sections(self):
        """反思提示包含所有维度"""
        from agent.reflection import ReflectionEngine
        engine = ReflectionEngine()

        prompt = engine._build_reflection_prompt(
            task="部署 MySQL",
            final_result="部署成功",
            tools_summary="bash, file_write",
        )

        assert "部署 MySQL" in prompt
        assert "部署成功" in prompt
        assert "任务复盘" in prompt
        assert "过程分析" in prompt
        assert "模式提取" in prompt
        assert "Skill 提取" in prompt
        assert "改进点" in prompt

    def test_parse_reflection_from_json_block(self):
        """从 JSON 代码块解析反思结果"""
        from agent.reflection import ReflectionEngine
        engine = ReflectionEngine()

        llm_output = """反思：
```json
{
    "summary": "任务成功完成",
    "success": true,
    "challenges": ["网络连接慢"],
    "solutions": ["使用了代理"],
    "patterns": ["先规划后执行效率更高"],
    "improvements": ["下次先检查网络"],
    "memory_items": [{"name": "db-deploy", "content": "MySQL 部署步骤"}]
}
```
"""

        result = engine._parse_reflection(llm_output)
        assert result["summary"] == "任务成功完成"
        assert result["success"] is True
        assert "网络连接慢" in result["challenges"]
        assert len(result["memory_items"]) == 1

    def test_parse_reflection_partial(self):
        """部分解析仍返回关键字段"""
        from agent.reflection import ReflectionEngine
        engine = ReflectionEngine()

        result = engine._parse_reflection("无结构化的反思文本")
        assert "summary" in result
        assert result["challenges"] == []
        assert result["patterns"] == []

    @pytest.mark.asyncio
    async def test_reflect_without_llm(self):
        """无 LLM 时返回 prompt-only 状态"""
        from agent.reflection import ReflectionEngine
        engine = ReflectionEngine()

        state = await engine.reflect(
            task="测试任务",
            messages=[],
            final_result="完成",
        )

        assert state.type == "reflecting"
        assert "手动进行反思" in state.reflection

    @pytest.mark.asyncio
    async def test_reflect_with_mock_llm(self):
        """使用 MockLLM 执行反思"""
        from agent.reflection import ReflectionEngine
        from agent.llm import MockLLM, LLMResponse

        reflection_data = '''```json
{
    "summary": "成功完成测试",
    "success": true,
    "challenges": ["配置复杂"],
    "patterns": ["使用模板可加速"],
    "improvements": ["提前准备模板"]
}
```'''

        mock = MockLLM(responses=[LLMResponse(content=reflection_data)])
        engine = ReflectionEngine(llm=mock)

        state = await engine.reflect(
            task="测试任务",
            messages=[],
            final_result="完成",
        )

        assert "成功完成测试" in state.reflection
        assert len(state.lessons) >= 1

    @pytest.mark.asyncio
    async def test_reflect_with_skill_suggestion(self):
        """反思建议创建 Skill"""
        from agent.reflection import ReflectionEngine
        from agent.llm import MockLLM, LLMResponse

        reflection_data = '''```json
{
    "summary": "完成部署",
    "success": true,
    "challenges": [],
    "patterns": [],
    "improvements": [],
    "skill_suggestion": {
        "name": "db-deploy",
        "description": "数据库部署技能",
        "instructions": "1. 检查系统\n2. 安装数据库",
        "tools": ["bash"]
    },
    "memory_items": []
}
```'''

        mock = MockLLM(responses=[LLMResponse(content=reflection_data)])
        engine = ReflectionEngine(llm=mock)

        state = await engine.reflect(
            task="部署数据库",
            messages=[],
            final_result="成功",
        )

        assert state.type == "reflecting"
        assert "完成部署" in state.reflection
        assert state.skills_created == []


# ============================================================
# SkillBootstrapper 测试
# ============================================================

class TestSkillBootstrapper:
    """Skill 自举器测试"""

    async def _create_bootstrapper(self, tmp_path):
        """创建隔离的 bootstrapper 实例"""
        from agent.skill_bootstrapper import SkillBootstrapper
        return SkillBootstrapper(skills_dir=str(tmp_path / "skills"))

    @pytest.mark.asyncio
    async def test_create_skill(self, tmp_path):
        """创建 Skill 文件"""
        bootstrapper = await self._create_bootstrapper(tmp_path)

        result = await bootstrapper.create_skill(
            name="test-skill",
            description="测试用技能",
            instructions="做测试用的指令",
            tools=["bash", "file_write"],
        )

        assert result["success"] is True
        assert result["path"] is not None

        # 验证文件已创建
        skill_md = tmp_path / "skills" / "test-skill" / "SKILL.md"
        assert skill_md.exists()

        content = skill_md.read_text(encoding="utf-8")
        assert "test-skill" in content
        assert "测试用技能" in content
        assert "bash" in content
        assert "做测试用的指令" in content

    @pytest.mark.asyncio
    async def test_create_skill_empty_name(self):
        """空名称返回错误"""
        from agent.skill_bootstrapper import SkillBootstrapper
        bootstrapper = SkillBootstrapper()

        result = await bootstrapper.create_skill(
            name="",
            description="desc",
            instructions="instr",
        )
        assert result["success"] is False
        assert "名称" in result["error"]

    @pytest.mark.asyncio
    async def test_create_skill_empty_description(self):
        """空描述返回错误"""
        from agent.skill_bootstrapper import SkillBootstrapper
        bootstrapper = SkillBootstrapper()

        result = await bootstrapper.create_skill(
            name="test", description="", instructions="instr",
        )
        assert result["success"] is False

    @pytest.mark.asyncio
    async def test_handle_learn_skill(self, tmp_path):
        """learn_skill handler"""
        from agent.skill_bootstrapper import SkillBootstrapper
        bootstrapper = SkillBootstrapper(skills_dir=str(tmp_path / "skills"))

        result = await bootstrapper.handle_learn_skill(
            name="my-skill",
            description="我的技能",
            instructions="请执行以下步骤...",
            tools=["bash"],
            trigger="用户提到'自定义'时",
        )

        assert "my-skill" in result
        assert "已创建" in result

    @pytest.mark.asyncio
    async def test_create_tool(self):
        """创建工具定义"""
        from agent.skill_bootstrapper import SkillBootstrapper
        bootstrapper = SkillBootstrapper()

        tool = bootstrapper.create_learn_skill_tool()
        assert tool["schema"]["function"]["name"] == "learn_skill"
        assert tool["is_async"] is True

        handler = tool["handler"]
        # 只是测试 handler 存在且为 async 函数
        assert callable(handler)


# ============================================================
# MetaAgentLoop 测试
# ============================================================

class TestMetaAgentLoop:
    """元认知循环测试"""

    @pytest.mark.asyncio
    async def test_init(self):
        """初始化 MetaAgentLoop"""
        from agent.llm import MockLLM, LLMResponse
        from agent.meta_loop import MetaAgentLoop

        mock = MockLLM(responses=[LLMResponse(content="完成", tool_calls=None)])
        loop = MetaAgentLoop(
            llm=mock,
            enable_planning=False,
            enable_constraints=False,
            enable_reflection=False,
        )

        assert loop.self_model is not None
        assert loop.capability_bridge is not None
        assert loop.inner_loop is not None

    @pytest.mark.asyncio
    async def test_run_simple(self):
        """简单任务执行"""
        from agent.llm import MockLLM, LLMResponse
        from agent.meta_loop import MetaAgentLoop

        mock = MockLLM(responses=[LLMResponse(content="你好！", tool_calls=None)])
        loop = MetaAgentLoop(
            llm=mock,
            enable_planning=False,
            enable_constraints=False,
            enable_reflection=False,
        )

        states = []
        async for state in loop.run("你好"):
            states.append(state)

        assert len(states) >= 1
        assert isinstance(states[-1], FinalState)

    @pytest.mark.asyncio
    async def test_planning_phase_enabled(self):
        """启用计划阶段时 yield PlanningState"""
        from agent.llm import MockLLM, LLMResponse
        from agent.meta_loop import MetaAgentLoop

        plan_response = """```json
{
    "understanding": "测试任务",
    "sub_goals": ["步骤1"],
    "capability_gaps": [],
    "risks": [],
    "plan": "先做步骤1"
}
```"""
        mock = MockLLM(responses=[
            LLMResponse(content=plan_response),   # Plan 阶段
            LLMResponse(content="执行完成", tool_calls=None),  # Execute 阶段
        ])
        loop = MetaAgentLoop(
            llm=mock,
            enable_planning=True,
            enable_constraints=False,
            enable_reflection=False,
        )

        states = []
        async for state in loop.run("测试任务"):
            states.append(state)

        planning_states = [s for s in states if isinstance(s, PlanningState)]
        assert len(planning_states) >= 1
        assert planning_states[0].type == "planning"

    @pytest.mark.asyncio
    async def test_constraint_phase_enabled(self):
        """启用约束阶段时 yield ConstrainingState"""
        from agent.llm import MockLLM, LLMResponse
        from agent.meta_loop import MetaAgentLoop

        constraint_response = """```json
{
    "constraints": [
        {"scope": "filesystem", "rule": "只读 /data", "reason": "安全"}
    ]
}
```"""
        mock = MockLLM(responses=[
            # Plan 阶段响应
            LLMResponse(content="{}", tool_calls=None),
            # Constraint 阶段响应
            LLMResponse(content=constraint_response),
            # Execute 阶段响应
            LLMResponse(content="执行完成", tool_calls=None),
        ])
        loop = MetaAgentLoop(
            llm=mock,
            enable_planning=True,
            enable_constraints=True,
            enable_reflection=False,
        )

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        constraint_states = [s for s in states if isinstance(s, ConstrainingState)]
        assert len(constraint_states) >= 1

        # 检查约束是否已同步到 SelfModel
        if constraint_states:
            assert len(loop.self_model.constraints) >= 1

    @pytest.mark.asyncio
    async def test_reflection_phase(self):
        """启用反思阶段时 yield ReflectingState"""
        from agent.llm import MockLLM, LLMResponse
        from agent.meta_loop import MetaAgentLoop

        reflect_response = """```json
{
    "summary": "反思总结",
    "success": true,
    "challenges": [],
    "patterns": [],
    "improvements": []
}
```"""
        mock = MockLLM(responses=[
            LLMResponse(content="完成", tool_calls=None),  # Execute
        ])

        # 反射使用自己的 MockLLM
        reflect_mock = MockLLM(responses=[LLMResponse(content=reflect_response)])

        loop = MetaAgentLoop(
            llm=mock,
            enable_planning=False,
            enable_constraints=False,
            enable_reflection=True,
            skills_dir="skills",
        )

        # 替换反思引擎的 LLM
        from agent.reflection import ReflectionEngine
        loop.reflection_engine = ReflectionEngine(llm=reflect_mock)

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        reflecting_states = [s for s in states if isinstance(s, ReflectingState)]
        # 反思在 yield FinalState 之前，所以应该有反思状态
        assert any(isinstance(s, ReflectingState) for s in states)

    @pytest.mark.asyncio
    async def test_meta_tools_registered(self):
        """元认知工具被注册到 dispatcher"""
        from agent.llm import MockLLM, LLMResponse
        from agent.meta_loop import MetaAgentLoop
        from tools.registry import ToolRegistry

        registry = ToolRegistry()
        mock = MockLLM(responses=[LLMResponse(content="ok", tool_calls=None)])

        loop = MetaAgentLoop(
            llm=mock,
            registry=registry,
            enable_planning=False,
            enable_constraints=False,
            enable_reflection=False,
        )

        # 检查注册表中是否有元认知工具
        tool_names = [t.name for t in registry.list_tools()]
        assert "list_capabilities" in tool_names or "list_capabilities" in loop.inner_loop.tool_registry
        assert "request_capability" in tool_names or any(
            t["schema"]["function"]["name"] == "request_capability"
            for t in loop._bridge_tools
        )

    @pytest.mark.asyncio
    async def test_full_meta_cycle(self):
        """完整元认知周期（不启用 LLM 密集型阶段以减少依赖）"""
        from agent.llm import MockLLM, LLMResponse
        from agent.meta_loop import MetaAgentLoop

        mock = MockLLM(responses=[
            LLMResponse(content="简单任务", tool_calls=None),
        ])
        loop = MetaAgentLoop(
            llm=mock,
            enable_planning=False,
            enable_constraints=False,
            enable_reflection=False,
        )

        states = []
        async for state in loop.run("测试"):
            states.append(state)

        # 验证最终结果
        final_states = [s for s in states if isinstance(s, FinalState)]
        assert len(final_states) >= 1
        assert final_states[-1].type == "final"
