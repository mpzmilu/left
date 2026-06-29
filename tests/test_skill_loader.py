"""
SKILL.md 解析器单元测试
=======================
测试 SkillLoader 的扫描、解析、字段提取功能。
"""

import pytest
from pathlib import Path

from skills.skill_loader import SkillLoader, Skill


# ============================================================
# 测试数据
# ============================================================

SAMPLE_SKILL_MD = """---
name: test-skill
description: 测试技能
metadata:
  version: 1.0.0
  author: tester
  trigger: 用户说 test
tools: ["search", "memory"]
mcp_servers: ["filesystem"]
max_rounds: 50
---

## Instructions

这是测试技能的指令内容。

## Trigger

When user says "test".
"""

MINIMAL_SKILL_MD = """---
name: minimal-skill
description: 最小技能
---

Just some instructions.
"""

NO_FRONTMATTER_MD = """# No Frontmatter

Just body content.
"""

MALFORMED_FRONTMATTER = """---
name: broken
description: |
  this is
  a literal
  block
---

Body
"""


# ============================================================
# 解析测试
# ============================================================

class TestSkillMdParsing:
    """SKILL.md 解析测试"""

    def test_parse_full_skill(self, tmp_path: Path):
        """完整的 SKILL.md 应正确解析所有字段"""
        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text(SAMPLE_SKILL_MD, encoding="utf-8")

        skill = SkillLoader._parse_skill_md(skill_md)
        assert skill.name == "test-skill"
        assert skill.description == "测试技能"
        assert skill.metadata["version"] == "1.0.0"
        assert skill.metadata["author"] == "tester"
        assert skill.tools == ["search", "memory"]
        assert skill.mcp_servers == ["filesystem"]
        assert skill.max_rounds == 50
        assert "这是测试技能的指令内容" in skill.instructions
        assert "When user says" in skill.instructions

    def test_parse_minimal_skill(self, tmp_path: Path):
        """最小 SKILL.md 应使用默认值"""
        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text(MINIMAL_SKILL_MD, encoding="utf-8")

        skill = SkillLoader._parse_skill_md(skill_md)
        assert skill.name == "minimal-skill"
        assert skill.description == "最小技能"
        assert skill.tools == []
        assert skill.mcp_servers == []
        assert skill.max_rounds == 30  # 默认值

    def test_parse_no_frontmatter(self, tmp_path: Path):
        """无 frontmatter 时应全部作为 body"""
        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text(NO_FRONTMATTER_MD, encoding="utf-8")

        skill = SkillLoader._parse_skill_md(skill_md)
        assert skill.name == skill_md.parent.name  # 回退到目录名
        assert skill.instructions == NO_FRONTMATTER_MD.strip()

    def test_parse_name_fallback_to_dirname(self, tmp_path: Path):
        """无 name 字段时应以目录名回退"""
        skill_dir = tmp_path / "my-custom-skill"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("---\ndescription: no name\n---\n\nBody", encoding="utf-8")

        skill = SkillLoader._parse_skill_md(skill_md)
        assert skill.name == "my-custom-skill"

    def test_parse_empty_frontmatter(self, tmp_path: Path):
        """空的 frontmatter 应正常处理"""
        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\n---\n\nBody only", encoding="utf-8")

        skill = SkillLoader._parse_skill_md(skill_md)
        assert skill.instructions == "Body only"
        assert skill.name == skill_md.parent.name

    def test_split_frontmatter(self):
        """frontmatter 分割测试"""
        fm, body = SkillLoader._split_frontmatter(SAMPLE_SKILL_MD)
        assert fm["name"] == "test-skill"
        assert "这是测试技能的指令内容" in body

    def test_split_no_frontmatter(self):
        """无 frontmatter 时返回空 dict"""
        fm, body = SkillLoader._split_frontmatter(NO_FRONTMATTER_MD)
        assert fm == {}
        assert "No Frontmatter" in body


# ============================================================
# 扫描测试
# ============================================================

class TestSkillScanning:
    """技能目录扫描测试"""

    def test_scan_skills_directory(self, tmp_path: Path):
        """扫描目录下所有技能"""
        # 创建两个技能目录
        for name in ["skill-a", "skill-b"]:
            skill_dir = tmp_path / name
            skill_dir.mkdir()
            skill_md = skill_dir / "SKILL.md"
            skill_md.write_text(f"---\nname: {name}\ndescription: {name} desc\n---\n\nBody",
                                encoding="utf-8")

        loader = SkillLoader()
        skills = loader.scan_skills(tmp_path)
        assert len(skills) == 2
        names = {s.name for s in skills}
        assert names == {"skill-a", "skill-b"}

    def test_scan_empty_directory(self, tmp_path: Path):
        """空目录返回空列表"""
        loader = SkillLoader()
        skills = loader.scan_skills(tmp_path)
        assert skills == []

    def test_scan_non_existent_directory(self):
        """不存在的目录返回空列表"""
        loader = SkillLoader()
        skills = loader.scan_skills("/nonexistent/path")
        assert skills == []

    def test_scan_skip_dirs_without_skill_md(self, tmp_path: Path):
        """没有 SKILL.md 的目录应跳过"""
        no_skill_dir = tmp_path / "no-skill"
        no_skill_dir.mkdir()
        # 不创建 SKILL.md

        loader = SkillLoader()
        skills = loader.scan_skills(tmp_path)
        assert len(skills) == 0

    def test_scan_from_project_skills_dir(self):
        """扫描项目 skills/ 目录（应找到 demo-skill）"""
        loader = SkillLoader(skills_dir="skills")
        skills = loader.scan_skills()
        names = {s.name for s in skills}
        assert "demo-skill" in names


# ============================================================
# Skill 数据结构测试
# ============================================================

class TestSkillData:
    """Skill 数据类测试"""

    def test_has_references_true(self, tmp_path: Path):
        """有 references/ 目录返回 True"""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()
        (skill_dir / "references").mkdir()

        skill = Skill(directory=skill_dir, name="test")
        assert skill.has_references is True

    def test_has_references_false(self, tmp_path: Path):
        """无 references/ 目录返回 False"""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()

        skill = Skill(directory=skill_dir, name="test")
        assert skill.has_references is False

    def test_has_scripts_true(self, tmp_path: Path):
        """有 scripts/ 目录返回 True"""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()
        (skill_dir / "scripts").mkdir()

        skill = Skill(directory=skill_dir, name="test")
        assert skill.has_scripts is True

    def test_summary_format(self):
        """summary 应包含技能名和描述"""
        skill = Skill(
            directory=Path("/tmp"),
            name="my-skill",
            description="这是一个演示技能",
        )
        summary = skill.summary
        assert "my-skill" in summary
        assert "演示技能" in summary
        assert len(summary) <= 200

    def test_load_single_skill(self, tmp_path: Path):
        """load_skill 应加载单个文件"""
        skill_dir = tmp_path / "single-skill"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(SAMPLE_SKILL_MD, encoding="utf-8")

        loader = SkillLoader()
        skill = loader.load_skill(skill_md)
        assert skill.name == "test-skill"
        assert skill.max_rounds == 50

    def test_load_skill_not_found(self, tmp_path: Path):
        """不存在的文件应抛出 FileNotFoundError"""
        loader = SkillLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_skill(tmp_path / "nonexistent.md")
