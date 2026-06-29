"""
Skill 自举器
===========
从 Agent 的执行经验中提取并创建可复用的 Skill。

由 learn_skill 工具触发，或在反思阶段自动调用。

流程：
1. 收到 Skill 定义（名称、描述、指令、依赖工具）
2. 验证必填字段
3. 生成标准 SKILL.md 文件（YAML frontmatter + Markdown body）
4. 可选创建 references/ 和 scripts/ 目录
5. 通知 SkillLoader 刷新
"""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# Learn Skill 工具 Schema
# ----------------------------------------------------------------

LEARN_SKILL_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "learn_skill",
        "description": (
            "从当前经验中创建一个可复用的 Skill。"
            "当你完成了一个有价值的操作模式、且该模式可能在未来重复使用时，"
            "调用此工具将经验沉淀为标准 SKILL.md 文件。"
            "创建后，该 Skill 可在未来任务中加载使用。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Skill 名称（kebab-case，如 mysql-admin）",
                },
                "description": {
                    "type": "string",
                    "description": "简短描述（一句话说明此 Skill 的用途）",
                },
                "instructions": {
                    "type": "string",
                    "description": "Skill 指令（详细的 Markdown 格式的行为说明）",
                },
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "依赖的全局工具名列表（如 [\"bash\", \"file_write\"]）",
                },
                "trigger": {
                    "type": "string",
                    "description": "触发条件描述（可选，如【当用户提到数据库时】）",
                },
            },
            "required": ["name", "description", "instructions"],
        },
    },
}

# SKILL.md 模板
SKILL_MD_TEMPLATE = """---
name: {name}
description: {description}
metadata:
  version: 1.0.0
  author: agent-self
  trigger: {trigger}
tools: {tools_str}
max_rounds: 30
---

## 指令 (Instructions)

{instructions}

## 来源

此 Skill 由 Agent 在执行过程中自动沉淀生成。
"""


# ----------------------------------------------------------------
# SkillBootstrapper
# ----------------------------------------------------------------

class SkillBootstrapper:
    """
    Skill 自举器：从 Agent 执行经验中提取并创建 Skill。

    由 learn_skill 工具触发，或在反思阶段自动调用。

    生成的 SKILL.md 遵循 skills/skill_loader.py 的标准格式：
    - YAML frontmatter（name/description/metadata/tools/max_rounds）
    - Markdown body（instructions）
    """

    def __init__(self, skills_dir: str | Path = "skills"):
        """
        初始化 Skill 自举器

        Args:
            skills_dir: Skill 存放根目录
        """
        self.skills_dir = Path(skills_dir)

    # ----------------------------------------------------------------
    # 创建 Skill
    # ----------------------------------------------------------------

    async def create_skill(
        self,
        name: str,
        description: str,
        instructions: str,
        tools: list[str] | None = None,
        trigger: str = "",
    ) -> dict:
        """
        创建一个新的 SKILL.md 文件

        Args:
            name: Skill 名称（kebab-case）
            description: 简短描述
            instructions: Skill 指令（Markdown）
            tools: 依赖工具列表
            trigger: 触发条件

        Returns:
            dict: {"success": bool, "path": str|None, "error": str|None}
        """
        # ----- 验证 -----
        name = name.strip().lower().replace(" ", "-")
        if not name:
            return {"success": False, "path": None, "error": "Skill 名称不能为空"}

        if not description.strip():
            return {"success": False, "path": None, "error": "Skill 描述不能为空"}

        if not instructions.strip():
            return {"success": False, "path": None, "error": "Skill 指令不能为空"}

        # ----- 确保目录存在 -----
        skill_dir = self.skills_dir / name
        try:
            skill_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.error("创建 Skill 目录失败: %s", e)
            return {"success": False, "path": None, "error": f"目录创建失败: {e}"}

        # ----- 生成 SKILL.md -----
        tools_str = str(tools or [])
        skill_content = SKILL_MD_TEMPLATE.format(
            name=name,
            description=description.strip(),
            trigger=trigger.strip() or "通用",
            tools_str=tools_str,
            instructions=instructions.strip(),
        )

        skill_md_path = skill_dir / "SKILL.md"
        try:
            skill_md_path.write_text(skill_content, encoding="utf-8")
            logger.info("Skill 文件已创建: %s", skill_md_path)
        except OSError as e:
            logger.error("写入 SKILL.md 失败: %s", e)
            return {"success": False, "path": None, "error": f"文件写入失败: {e}"}

        # ----- 可选创建子目录 -----
        ref_dir = skill_dir / "references"
        ref_dir.mkdir(exist_ok=True)

        scripts_dir = skill_dir / "scripts"
        scripts_dir.mkdir(exist_ok=True)

        # ----- 验证生成的 Skill 可解析 -----
        try:
            from skills.skill_loader import SkillLoader
            loader = SkillLoader()
            skill = loader.load_skill(skill_md_path)
            logger.debug("Skill 可解析: %s", skill.name)
        except Exception as e:
            logger.warning("Skill 文件已创建但解析验证失败: %s", e)

        return {
            "success": True,
            "path": str(skill_md_path),
            "error": None,
        }

    # ----------------------------------------------------------------
    # 工具 handler
    # ----------------------------------------------------------------

    async def handle_learn_skill(
        self,
        name: str,
        description: str,
        instructions: str,
        tools: list[str] | None = None,
        trigger: str = "",
    ) -> str:
        """
        learn_skill 工具的 handler

        Args:
            name: Skill 名称
            description: 描述
            instructions: 指令
            tools: 依赖工具
            trigger: 触发条件

        Returns:
            str: 操作结果描述
        """
        result = await self.create_skill(
            name=name,
            description=description,
            instructions=instructions,
            tools=tools,
            trigger=trigger,
        )

        if result["success"]:
            return (
                f"Skill '{name}' 已创建。\n"
                f"路径: {result['path']}\n"
                f"该 Skill 可在后续任务中加载使用。"
            )
        return f"Skill 创建失败: {result['error']}"

    def create_learn_skill_tool(self) -> dict:
        """
        创建 learn_skill 工具定义

        Returns:
            dict: {schema, handler}
        """
        schema = dict(LEARN_SKILL_TOOL_SCHEMA)
        bootstrapper = self

        async def handler(
            name: str,
            description: str,
            instructions: str,
            tools: list[str] | None = None,
            trigger: str = "",
        ) -> str:
            return await bootstrapper.handle_learn_skill(
                name=name,
                description=description,
                instructions=instructions,
                tools=tools or [],
                trigger=trigger,
            )

        return {"schema": schema, "handler": handler, "is_async": True}
