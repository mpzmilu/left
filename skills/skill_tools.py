"""
条件注册工具 — Skill 系统
========================
定义 Skill 系统的三个条件注册工具：

1. load_skill: 始终注册，LLM 通过它加载技能
2. read_skill_resource: 仅当技能有 references/ 目录时注册
3. run_skill_script: 仅当技能有 scripts/ 目录时注册

工具名使用 scoped 命名（skill_load / skill_read_resource / skill_run_script），
避免与全局工具冲突。
"""

import logging
from typing import Any

from skills.skill_service import SkillService

logger = logging.getLogger(__name__)


# ============================================================
# Tool 1: load_skill（始终注册）
# ============================================================

LOAD_SKILL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "skill_load",
        "description": "加载一个技能（Skill）。"
                       "加载后获取技能完整指令和可用的 MCP 工具。"
                       "使用 advertise 阶段了解的技能名称来调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "技能名称（如 demo-skill）",
                },
            },
            "required": ["skill_name"],
        },
    },
}


def create_load_skill_tool(skill_service: SkillService) -> dict:
    """
    创建 load_skill 工具

    始终注册，是四阶段加载的入口。

    Args:
        skill_service: SkillService 实例

    Returns:
        dict: 含 schema 和 handler 的工具定义
    """
    schema = dict(LOAD_SKILL_SCHEMA)

    async def handler(skill_name: str, **kwargs: Any) -> str:
        """
        处理 load_skill 调用

        Args:
            skill_name: 技能名称

        Returns:
            str: 技能加载结果（指令文本或错误信息）
        """
        try:
            result = await skill_service.load_skill(skill_name)
            if result.get("error"):
                return result["error"]

            parts = [
                f"# 技能: {result['name']}",
                f"",
                result.get("instructions", ""),
            ]

            # MCP 工具信息
            mcp_tools = result.get("mcp_tools", [])
            if mcp_tools:
                tool_names = [t.get("function", {}).get("name", "?") for t in mcp_tools]
                parts.append(f"\n## 已注入 MCP 工具\n- " + "\n- ".join(tool_names))

            # 附加能力
            caps = []
            if result.get("has_references"):
                caps.append("📄 支持读取资源文件（read_skill_resource）")
            if result.get("has_scripts"):
                caps.append("⚙️  支持执行脚本（run_skill_script）")
            if caps:
                parts.append(f"\n## 附加能力\n" + "\n".join(caps))

            return "\n".join(parts)

        except Exception as e:
            logger.exception("load_skill 执行异常")
            return f"错误: 加载技能失败: {e}"

    return {
        "schema": schema,
        "handler": handler,
        "is_async": True,
    }


# ============================================================
# Tool 2: read_skill_resource（条件注册）
# ============================================================

READ_RESOURCE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "skill_read_resource",
        "description": "读取已加载技能 references/ 目录下的资源文件。"
                       "仅当技能有 references/ 目录时可用。",
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "技能名称",
                },
                "path": {
                    "type": "string",
                    "description": "资源文件路径（相对 references/ 目录）",
                },
            },
            "required": ["skill_name", "path"],
        },
    },
}


def create_read_resource_tool(skill_service: SkillService) -> dict:
    """
    创建 read_skill_resource 工具

    仅当技能有 references/ 目录时注册。

    Args:
        skill_service: SkillService 实例

    Returns:
        dict: 含 schema 和 handler 的工具定义
    """
    schema = dict(READ_RESOURCE_SCHEMA)

    async def handler(skill_name: str, path: str, **kwargs: Any) -> str:
        """
        处理 read_skill_resource 调用

        Args:
            skill_name: 技能名称
            path: 资源文件相对路径

        Returns:
            str: 文件内容或错误信息
        """
        return await skill_service.read_resource(skill_name, path)

    return {
        "schema": schema,
        "handler": handler,
        "is_async": True,
    }


# ============================================================
# Tool 3: run_skill_script（条件注册）
# ============================================================

RUN_SCRIPT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "skill_run_script",
        "description": "执行已加载技能 scripts/ 目录下的脚本。"
                       "仅当技能有 scripts/ 目录时可用。"
                       "脚本执行有 30 秒超时限制。",
        "parameters": {
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "技能名称",
                },
                "script": {
                    "type": "string",
                    "description": "脚本文件名",
                },
                "args": {
                    "type": "string",
                    "description": "脚本参数（空格分隔，可选）",
                },
            },
            "required": ["skill_name", "script"],
        },
    },
}


def create_run_script_tool(skill_service: SkillService) -> dict:
    """
    创建 run_skill_script 工具

    仅当技能有 scripts/ 目录时注册。

    Args:
        skill_service: SkillService 实例

    Returns:
        dict: 含 schema 和 handler 的工具定义
    """
    schema = dict(RUN_SCRIPT_SCHEMA)

    async def handler(skill_name: str, script: str, args: str = "", **kwargs: Any) -> str:
        """
        处理 run_skill_script 调用

        Args:
            skill_name: 技能名称
            script: 脚本文件名
            args: 脚本参数

        Returns:
            str: 执行输出或错误信息
        """
        return await skill_service.run_script(skill_name, script, args)

    return {
        "schema": schema,
        "handler": handler,
        "is_async": True,
    }


# ============================================================
# 注册辅助函数
# ============================================================

def register_skill_tools(
    registry: Any,
    skill_service: SkillService,
) -> list[str]:
    """
    将 Skill 条件工具注册到 ToolRegistry

    - load_skill: 始终注册
    - read_skill_resource: 有 references/ 目录时注册
    - run_skill_script: 有 scripts/ 目录时注册

    Args:
        registry: ToolRegistry 实例
        skill_service: SkillService 实例

    Returns:
        list[str]: 注册的工具名列表
    """
    registered: list[str] = []

    # --- load_skill（始终） ---
    load_tool = create_load_skill_tool(skill_service)
    registry.register(
        name="skill_load",
        handler=load_tool["handler"],
        schema=load_tool["schema"]["function"]["parameters"],
        description=load_tool["schema"]["function"]["description"],
        is_async=load_tool.get("is_async", True),
        toolset="skill",
        overwrite=True,
    )
    registered.append("skill_load")

    # --- read_skill_resource（条件） ---
    skills = skill_service._get_all_skills()
    has_any_references = any(s.has_references for s in skills)
    if has_any_references:
        read_tool = create_read_resource_tool(skill_service)
        registry.register(
            name="skill_read_resource",
            handler=read_tool["handler"],
            schema=read_tool["schema"]["function"]["parameters"],
            description=read_tool["schema"]["function"]["description"],
            is_async=read_tool.get("is_async", True),
            toolset="skill",
            overwrite=True,
        )
        registered.append("skill_read_resource")
        logger.debug("注册 skill_read_resource（有技能含 references/）")

    # --- run_skill_script（条件） ---
    has_any_scripts = any(s.has_scripts for s in skills)
    if has_any_scripts:
        run_tool = create_run_script_tool(skill_service)
        registry.register(
            name="skill_run_script",
            handler=run_tool["handler"],
            schema=run_tool["schema"]["function"]["parameters"],
            description=run_tool["schema"]["function"]["description"],
            is_async=run_tool.get("is_async", True),
            toolset="skill",
            overwrite=True,
        )
        registered.append("skill_run_script")
        logger.debug("注册 skill_run_script（有技能含 scripts/）")

    logger.info("Skill 工具注册完成: %s", registered)
    return registered
