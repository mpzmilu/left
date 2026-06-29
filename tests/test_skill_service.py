"""
Skill Service 四阶段加载测试
===========================
测试 SkillService 的 Advertise → Load → Read → Execute 四阶段。
"""

import pytest
from pathlib import Path

from skills.skill_loader import SkillLoader, Skill
from skills.skill_service import SkillService, MockMcpService
from skills.skill_tools import (
    create_load_skill_tool,
    create_read_resource_tool,
    create_run_script_tool,
    register_skill_tools,
)
from tools.registry import ToolRegistry


# ============================================================
# Phase 1: Advertise 测试
# ============================================================

class TestAdvertise:
    """Phase 1 — 技能广告测试"""

    def test_advertise_with_skills(self):
        """存在技能时返回广告文本"""
        service = SkillService(skills_dir="skills")
        adv = service.advertise()
        assert "demo-skill" in adv
        assert "load_skill" in adv

    def test_advertise_empty(self, tmp_path: Path):
        """空技能目录返回空字符串"""
        service = SkillService(skills_dir=tmp_path)
        adv = service.advertise()
        assert adv == ""

    def test_advertise_compact(self):
        """紧凑广告"""
        service = SkillService(skills_dir="skills")
        adv = service.advertise_compact(max_skills=1)
        assert "demo-skill" in adv
        assert len(adv.split("\n")) <= 4  # header + 1 skill + footer

    def test_advertise_compact_empty(self, tmp_path: Path):
        """空目录紧凑广告返回空字符串"""
        service = SkillService(skills_dir=tmp_path)
        assert service.advertise_compact() == ""

    def test_advertise_includes_references_flag(self):
        """广告应标注有 references/ 和 scripts/ 的技能"""
        service = SkillService(skills_dir="skills")
        adv = service.advertise()
        assert "[references]" in adv
        assert "[scripts]" in adv


# ============================================================
# Phase 2: Load 测试
# ============================================================

class TestLoadSkill:
    """Phase 2 — 技能加载测试"""

    @pytest.mark.asyncio
    async def test_load_existing_skill(self):
        """加载存在的技能应返回完整指令"""
        service = SkillService(skills_dir="skills")
        result = await service.load_skill("demo-skill")

        assert result["name"] == "demo-skill"
        assert "指令 (Instructions)" in result["instructions"]
        assert result["has_references"] is True
        assert result["has_scripts"] is True
        assert result["max_rounds"] == 30
        assert result.get("error") is None

    @pytest.mark.asyncio
    async def test_load_nonexistent_skill(self):
        """加载不存在的技能应返回错误"""
        service = SkillService(skills_dir="skills")
        result = await service.load_skill("nonexistent-skill")

        assert "error" in result
        assert "未找到" in result["error"]

    @pytest.mark.asyncio
    async def test_load_with_mcp_service(self):
        """加载时应从 MCP 服务获取工具"""
        mcp = MockMcpService()
        service = SkillService(skills_dir="skills", mcp_service=mcp)
        result = await service.load_skill("demo-skill")

        assert len(result["mcp_tools"]) > 0
        # demo-skill 声明了 filesystem MCP 和 filesystem_read 工具
        tool_names = [t.get("function", {}).get("name", "") for t in result["mcp_tools"]]
        assert "filesystem_read" in tool_names

    @pytest.mark.asyncio
    async def test_load_marks_as_loaded(self):
        """加载后应标记为已加载"""
        service = SkillService(skills_dir="skills")
        assert service.is_loaded("demo-skill") is False

        await service.load_skill("demo-skill")
        assert service.is_loaded("demo-skill") is True

    @pytest.mark.asyncio
    async def test_get_loaded_skills(self):
        """获取已加载技能字典"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")

        loaded = service.get_loaded_skills()
        assert "demo-skill" in loaded
        assert loaded["demo-skill"].name == "demo-skill"


# ============================================================
# Phase 3: Read Resource 测试
# ============================================================

class TestReadResource:
    """Phase 3 — 资源读取测试"""

    @pytest.mark.asyncio
    async def test_read_existing_resource(self):
        """读取存在的资源应返回内容"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")

        content = await service.read_resource("demo-skill", "guide.md")
        assert "Demo Skill 参考指南" in content
        assert "四阶段加载" in content

    @pytest.mark.asyncio
    async def test_read_nonexistent_resource(self):
        """读取不存在的资源应返回错误"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")

        result = await service.read_resource("demo-skill", "nonexistent.txt")
        assert "错误" in result
        assert "不存在" in result

    @pytest.mark.asyncio
    async def test_read_from_unloaded_skill(self):
        """未加载的技能应自动尝试查找"""
        service = SkillService(skills_dir="skills")
        # 不先 load，直接 read
        content = await service.read_resource("demo-skill", "guide.md")
        # 应通过全量扫描找到技能
        assert "Demo Skill" in content

    @pytest.mark.asyncio
    async def test_path_traversal_prevention(self):
        """路径逃逸应被拦截"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")

        # 尝试逃逸
        result = await service.read_resource("demo-skill", "../../etc/passwd")
        assert "错误" in result
        assert "逃逸" in result

        # 绝对路径
        result = await service.read_resource("demo-skill", "/etc/passwd")
        assert "错误" in result

    @pytest.mark.asyncio
    async def test_read_without_references_dir(self, tmp_path: Path):
        """无 references/ 目录的技能应返回错误"""
        # 创建无 references 的技能
        skill_dir = tmp_path / "no-ref"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: no-ref\n---\n\nBody", encoding="utf-8",
        )

        service = SkillService(skills_dir=tmp_path)
        await service.load_skill("no-ref")

        result = await service.read_resource("no-ref", "any.txt")
        assert "错误" in result
        assert "没有 references" in result


# ============================================================
# Phase 4: Execute Script 测试
# ============================================================

class TestRunScript:
    """Phase 4 — 脚本执行测试"""

    @pytest.mark.asyncio
    async def test_run_existing_script(self):
        """执行存在的脚本应返回输出"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")

        output = await service.run_script("demo-skill", "hello.py")
        assert "Hello from demo-skill" in output

    @pytest.mark.asyncio
    async def test_run_script_with_args(self):
        """带参数的脚本执行"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")

        output = await service.run_script("demo-skill", "hello.py", "--verbose test")
        assert "Hello from demo-skill" in output
        # args 可能以多种方式展示
        assert "--verbose" in output or "verbose" in output or "test" in output

    @pytest.mark.asyncio
    async def test_run_nonexistent_script(self):
        """不存在的脚本应返回错误"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")

        result = await service.run_script("demo-skill", "nonexistent.py")
        assert "错误" in result
        assert "不存在" in result

    @pytest.mark.asyncio
    async def test_run_script_from_unloaded_skill(self):
        """未加载的技能应自动查找"""
        service = SkillService(skills_dir="skills")

        output = await service.run_script("demo-skill", "hello.py")
        assert "Hello from demo-skill" in output

    @pytest.mark.asyncio
    async def test_script_path_traversal(self):
        """脚本路径逃逸应被拦截"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")

        result = await service.run_script("demo-skill", "../../../test.py")
        assert "错误" in result

    @pytest.mark.asyncio
    async def test_run_without_scripts_dir(self, tmp_path: Path):
        """无 scripts/ 目录的技能应返回错误"""
        skill_dir = tmp_path / "no-scripts"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: no-scripts\n---\n\nBody", encoding="utf-8",
        )

        service = SkillService(skills_dir=tmp_path)
        await service.load_skill("no-scripts")

        result = await service.run_script("no-scripts", "any.py")
        assert "错误" in result
        assert "没有 scripts" in result


# ============================================================
# Skill Tools 工具测试
# ============================================================

class TestSkillTools:
    """Skill 条件注册工具测试"""

    def test_create_load_skill_tool(self):
        """load_skill 工具应包含 schema 和 handler"""
        service = SkillService(skills_dir="skills")
        tool = create_load_skill_tool(service)

        assert "schema" in tool
        assert "handler" in tool
        assert tool["schema"]["function"]["name"] == "skill_load"
        assert "skill_name" in tool["schema"]["function"]["parameters"]["properties"]

    @pytest.mark.asyncio
    async def test_load_skill_tool_handler(self):
        """load_skill handler 应返回指令文本"""
        service = SkillService(skills_dir="skills")
        tool = create_load_skill_tool(service)
        handler = tool["handler"]

        result = await handler(skill_name="demo-skill")
        assert "指令 (Instructions)" in result

    @pytest.mark.asyncio
    async def test_load_skill_tool_not_found(self):
        """load_skill handler 对不存在技能应返回错误"""
        service = SkillService(skills_dir="skills")
        tool = create_load_skill_tool(service)
        handler = tool["handler"]

        result = await handler(skill_name="invalid")
        assert "错误" in result or "未找到" in result

    def test_create_read_resource_tool(self):
        """read_skill_resource 工具 schema"""
        service = SkillService(skills_dir="skills")
        tool = create_read_resource_tool(service)
        assert tool["schema"]["function"]["name"] == "skill_read_resource"
        assert "skill_name" in tool["schema"]["function"]["parameters"]["properties"]
        assert "path" in tool["schema"]["function"]["parameters"]["properties"]

    def test_create_run_script_tool(self):
        """run_skill_script 工具 schema"""
        service = SkillService(skills_dir="skills")
        tool = create_run_script_tool(service)
        assert tool["schema"]["function"]["name"] == "skill_run_script"
        assert "skill_name" in tool["schema"]["function"]["parameters"]["properties"]
        assert "script" in tool["schema"]["function"]["parameters"]["properties"]

    def test_register_skill_tools(self):
        """注册到 ToolRegistry"""
        registry = ToolRegistry()
        service = SkillService(skills_dir="skills")

        names = register_skill_tools(registry, service)
        assert "skill_load" in names
        assert registry.has_tool("skill_load")

        # 检查条件注册（demo-skill 有 references 和 scripts）
        assert registry.has_tool("skill_read_resource")
        assert registry.has_tool("skill_run_script")


# ============================================================
# MCP Service 测试
# ============================================================

class TestMcpService:
    """MCP 服务集成测试"""

    @pytest.mark.asyncio
    async def test_mock_mcp_service_get_tools(self):
        """MockMcpService 返回预定义工具"""
        mcp = MockMcpService()
        tools = await mcp.get_tools(["filesystem"])

        assert len(tools) == 2
        names = [t["function"]["name"] for t in tools]
        assert "filesystem_read" in names
        assert "filesystem_write" in names

    @pytest.mark.asyncio
    async def test_mock_mcp_service_get_all(self):
        """get_all_tools 返回所有工具"""
        mcp = MockMcpService()
        tools = await mcp.get_all_tools()
        assert len(tools) == 2

    @pytest.mark.asyncio
    async def test_skill_service_mcp_integration(self):
        """SkillService 集成 MCP"""
        mcp = MockMcpService()
        service = SkillService(skills_dir="skills", mcp_service=mcp)

        result = await service.load_skill("demo-skill")
        assert len(result["mcp_tools"]) >= 1

        # MCP 工具应包含 demo-skill 声明所需的内容
        tool_names = [t["function"]["name"] for t in result["mcp_tools"]]
        assert len(tool_names) >= 1


# ============================================================
# Reset 测试
# ============================================================

class TestReset:
    """重置功能测试"""

    @pytest.mark.asyncio
    async def test_reset_clears_loaded_skills(self):
        """reset 应清空加载状态和缓存"""
        service = SkillService(skills_dir="skills")
        await service.load_skill("demo-skill")
        assert service.is_loaded("demo-skill") is True

        service.reset()
        assert service.is_loaded("demo-skill") is False
        assert service._all_skills is None
        assert len(service._loaded_skills) == 0
