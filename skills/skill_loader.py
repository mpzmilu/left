"""
SKILL.md 解析器
==============
Skill 系统的基础层：扫描技能目录，解析 SKILL.md 文件。

SKILL.md 格式：YAML frontmatter + Markdown body，用 --- 分隔。

```yaml
---
name: my-skill
description: 技能描述
metadata:
  version: 1.0.0
  author: system
tools: ["search", "memory"]
mcp_servers: ["filesystem"]
max_rounds: 30
---

## Instructions
You are a skill that...
```
"""

import logging
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 默认值常量
# ----------------------------------------------------------------

DEFAULT_MAX_ROUNDS = 30
SKILL_MD_FILENAME = "SKILL.md"


@dataclass
class Skill:
    """
    技能数据结构

    由 SkillLoader 解析 SKILL.md 后生成。
    """
    directory: Path
    """技能目录路径"""
    name: str
    """技能唯一标识名"""
    description: str = ""
    """技能描述（取自 frontmatter）"""
    metadata: dict[str, Any] = field(default_factory=dict)
    """元数据（version/author/requires 等）"""
    instructions: str = ""
    """SKILL.md 的 Markdown 正文（指令部分）"""
    tools: list[str] = field(default_factory=list)
    """依赖的全局工具名列表"""
    mcp_servers: list[str] = field(default_factory=list)
    """依赖的 MCP 服务器名列表"""
    max_rounds: int = DEFAULT_MAX_ROUNDS
    """技能专属最大迭代轮数"""

    @property
    def has_references(self) -> bool:
        """是否有 references/ 目录"""
        return (self.directory / "references").is_dir()

    @property
    def has_scripts(self) -> bool:
        """是否有 scripts/ 目录"""
        return (self.directory / "scripts").is_dir()

    @property
    def summary(self) -> str:
        """约 100 tokens 的摘要（用于 Advertise 阶段）"""
        return (
            f"技能: {self.name} | "
            f"描述: {self.description[:120]} | "
            f"触发: {self.metadata.get('trigger', '通用')}"
        )[:200]


class SkillLoader:
    """
    SKILL.md 解析器

    扫描指定目录下的所有子目录，查找 SKILL.md 文件并解析。
    """

    def __init__(self, skills_dir: str | Path = "skills"):
        """
        初始化 SkillLoader

        Args:
            skills_dir: 技能根目录
        """
        self.skills_dir = Path(skills_dir)

    # ----------------------------------------------------------------
    # 扫描
    # ----------------------------------------------------------------

    def scan_skills(self, directory: str | Path | None = None) -> list[Skill]:
        """
        扫描目录下所有技能

        遍历每个子目录，查找 SKILL.md 并解析。

        Args:
            directory: 待扫描目录（默认使用 skills_dir）

        Returns:
            list[Skill]: 解析成功的技能列表
        """
        base = Path(directory) if directory else self.skills_dir
        if not base.is_dir():
            logger.warning("技能目录不存在: %s", base)
            return []

        skills: list[Skill] = []
        for item in sorted(base.iterdir()):
            if not item.is_dir():
                continue
            skill_md = item / SKILL_MD_FILENAME
            if not skill_md.exists():
                continue
            try:
                skill = self._parse_skill_md(skill_md)
                skills.append(skill)
                logger.debug("扫描到技能: %s (%s)", skill.name, skill_md)
            except Exception as e:
                logger.warning("解析技能失败 %s: %s", skill_md, e)

        logger.info("技能扫描完成: %d 个技能", len(skills))
        return skills

    def load_skill(self, path: str | Path) -> Skill:
        """
        加载单个 SKILL.md 文件

        Args:
            path: SKILL.md 文件路径

        Returns:
            Skill: 解析后的技能对象

        Raises:
            FileNotFoundError: 文件不存在时抛出
            ValueError: frontmatter 解析失败时抛出
        """
        skill_md = Path(path)
        if not skill_md.exists():
            raise FileNotFoundError(f"SKILL.md 不存在: {skill_md}")
        return self._parse_skill_md(skill_md)

    # ----------------------------------------------------------------
    # 解析
    # ----------------------------------------------------------------

    @classmethod
    def _parse_skill_md(cls, path: Path) -> Skill:
        """
        解析单个 SKILL.md 文件

        Args:
            path: SKILL.md 文件路径

        Returns:
            Skill: 技能对象

        Raises:
            ValueError: frontmatter 或必填字段缺失
        """
        content = path.read_text(encoding="utf-8")
        frontmatter, body = cls._split_frontmatter(content)

        name = frontmatter.get("name", "")
        if not name:
            # 以目录名作为回退
            name = path.parent.name

        description = frontmatter.get("description", "")

        return Skill(
            directory=path.parent.resolve(),
            name=name,
            description=description,
            metadata=frontmatter.get("metadata", {}),
            instructions=body,
            tools=frontmatter.get("tools", []),
            mcp_servers=frontmatter.get("mcp_servers", []),
            max_rounds=frontmatter.get("max_rounds", DEFAULT_MAX_ROUNDS),
        )

    @staticmethod
    def _split_frontmatter(content: str) -> tuple[dict[str, Any], str]:
        """
        将 SKILL.md 拆分为 frontmatter 和 body

        Args:
            content: SKILL.md 完整内容

        Returns:
            tuple: (frontmatter_dict, body_str)
        """
        content = content.strip()
        if not content.startswith("---"):
            return {}, content

        # 查找第二个 ---
        parts = content.split("---", 2)
        if len(parts) < 3:
            return {}, parts[-1].strip()

        frontmatter_raw = parts[1].strip()
        body = parts[2].strip()

        if not frontmatter_raw:
            return {}, body

        try:
            frontmatter = yaml.safe_load(frontmatter_raw)
            if not isinstance(frontmatter, dict):
                logger.warning("frontmatter 非 dict 类型: %s", type(frontmatter))
                frontmatter = {}
        except yaml.YAMLError as e:
            logger.warning("frontmatter YAML 解析失败: %s", e)
            frontmatter = {}

        return frontmatter, body
