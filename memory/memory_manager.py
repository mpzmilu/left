"""
记忆管理器
=========
管理 Agent 的长期记忆，基于 MEMORY.md 和 USER.md 文件。

核心类：
- FileMemoryProvider: 提供记忆文件的 CRUD 操作
- MemoryTool: 供 Agent 调用的记忆管理工具 schema

记忆文件采用 Markdown 格式，每条记忆包含 YAML 前置元数据。
"""

import logging
import re
from pathlib import Path
from typing import ClassVar

from harness.scanner import SecurityScanner

logger = logging.getLogger(__name__)


MEMORY_ENTRY_TEMPLATE = """---
name: {name}
description: {description}
metadata:
  type: {entry_type}
---

{content}

"""


class FileMemoryProvider:
    """
    基于文件的记忆提供者

    操作 MEMORY.md（通用记忆）和 USER.md（用户偏好/信息）两个文件。
    所有写入操作均经过 SecurityScanner 安全扫描。

    Usage:
        memory = FileMemoryProvider(base_path=".")
        memory.add("project", "项目使用 FastAPI 框架")
        context = memory.prefetch_all()
    """

    MEMORY_FILENAME: ClassVar[str] = "MEMORY.md"
    USER_FILENAME: ClassVar[str] = "USER.md"

    def __init__(self, base_path: str | Path = "."):
        """
        初始化记忆管理器

        Args:
            base_path: 记忆文件存放的目录路径
        """
        self.base_path = Path(base_path)
        self.memory_path = self.base_path / self.MEMORY_FILENAME
        self.user_path = self.base_path / self.USER_FILENAME
        self._ensure_files_exist()

    # ----------------------------------------------------------------
    # 文件管理
    # ----------------------------------------------------------------

    def _ensure_files_exist(self) -> None:
        """确保记忆文件存在，不存在则创建空文件"""
        for path in [self.memory_path, self.user_path]:
            if not path.exists():
                path.write_text("", encoding="utf-8")
                logger.debug("创建记忆文件: %s", path)

    def _read_file(self, path: Path) -> str:
        """
        读取文件内容

        Args:
            path: 文件路径

        Returns:
            str: 文件内容，文件不存在或读取失败时返回空字符串
        """
        try:
            if path.exists():
                return path.read_text(encoding="utf-8")
        except OSError as e:
            logger.error("读取文件失败 %s: %s", path, e)
        return ""

    def _write_file(self, path: Path, content: str) -> bool:
        """
        安全写入文件（先扫描再写入）

        Args:
            path: 文件路径
            content: 写入内容

        Returns:
            bool: 写入成功返回 True
        """
        SecurityScanner.assert_safe(content)
        try:
            path.write_text(content, encoding="utf-8")
            logger.debug("写入文件成功: %s (%d 字符)", path, len(content))
            return True
        except OSError as e:
            logger.error("写入文件失败 %s: %s", path, e)
            return False

    # ----------------------------------------------------------------
    # 核心 CRUD 操作
    # ----------------------------------------------------------------

    def add(
        self,
        target: str = "general",
        content: str = "",
        description: str = "",
        entry_type: str = "reference",
    ) -> bool:
        """
        添加一条新记忆

        在 MEMORY.md 中追加一条新记忆条目。

        Args:
            target: 记忆名称/标识（slug 格式）
            content: 记忆内容
            description: 记忆描述（用于检索）
            entry_type: 记忆类型（user/feedback/project/reference）

        Returns:
            bool: 添加成功返回 True
        """
        if not content.strip():
            logger.warning("记忆内容为空，跳过写入")
            return False

        entry = MEMORY_ENTRY_TEMPLATE.format(
            name=target,
            description=description or target,
            entry_type=entry_type,
            content=content.strip(),
        )

        current = self._read_file(self.memory_path)
        if current and not current.endswith("\n"):
            current += "\n"
        new_content = current + entry
        return self._write_file(self.memory_path, new_content)

    def add_user(
        self,
        target: str = "user-info",
        content: str = "",
        description: str = "",
        entry_type: str = "user",
    ) -> bool:
        """
        添加用户记忆（写入 USER.md）

        Args:
            target: 记忆名称/标识
            content: 记忆内容
            description: 记忆描述
            entry_type: 记忆类型

        Returns:
            bool: 添加成功返回 True
        """
        if not content.strip():
            logger.warning("用户记忆内容为空，跳过写入")
            return False

        entry = MEMORY_ENTRY_TEMPLATE.format(
            name=target,
            description=description or target,
            entry_type=entry_type,
            content=content.strip(),
        )

        current = self._read_file(self.user_path)
        if current and not current.endswith("\n"):
            current += "\n"
        new_content = current + entry
        return self._write_file(self.user_path, new_content)

    def replace(self, old_text: str, content: str) -> bool:
        """
        替换已有记忆内容（MEMORY.md）

        在 MEMORY.md 中查找 old_text 并替换为新内容。
        如果 old_text 不唯一，只替换第一个匹配。

        Args:
            old_text: 要被替换的文本
            content: 新内容

        Returns:
            bool: 替换成功返回 True
        """
        current = self._read_file(self.memory_path)
        if old_text not in current:
            logger.warning("未找到要替换的文本: '%s'", old_text[:50])
            return False

        new_content = current.replace(old_text, content, 1)
        return self._write_file(self.memory_path, new_content)

    def replace_user(self, old_text: str, content: str) -> bool:
        """
        替换用户记忆内容（USER.md）

        Args:
            old_text: 要被替换的文本
            content: 新内容

        Returns:
            bool: 替换成功返回 True
        """
        current = self._read_file(self.user_path)
        if old_text not in current:
            logger.warning("未找到要替换的用户文本: '%s'", old_text[:50])
            return False

        new_content = current.replace(old_text, content, 1)
        return self._write_file(self.user_path, new_content)

    def remove(self, old_text: str) -> bool:
        """
        删除记忆内容（MEMORY.md）

        Args:
            old_text: 要删除的文本

        Returns:
            bool: 删除成功返回 True
        """
        current = self._read_file(self.memory_path)
        if old_text not in current:
            logger.warning("未找到要删除的文本: '%s'", old_text[:50])
            return False

        new_content = current.replace(old_text, "", 1)
        # 清理多余空行
        new_content = re.sub(r"\n{3,}", "\n\n", new_content)
        return self._write_file(self.memory_path, new_content)

    def remove_user(self, old_text: str) -> bool:
        """
        删除用户记忆内容（USER.md）

        Args:
            old_text: 要删除的文本

        Returns:
            bool: 删除成功返回 True
        """
        current = self._read_file(self.user_path)
        if old_text not in current:
            logger.warning("未找到要删除的用户文本: '%s'", old_text[:50])
            return False

        new_content = current.replace(old_text, "", 1)
        new_content = re.sub(r"\n{3,}", "\n\n", new_content)
        return self._write_file(self.user_path, new_content)

    # ----------------------------------------------------------------
    # 预取与上下文构建
    # ----------------------------------------------------------------

    def prefetch_all(self) -> str:
        """
        预取所有记忆内容

        读取 MEMORY.md 和 USER.md 的全部内容并合并。
        返回空字符串表示无记忆内容。

        Returns:
            str: 合并后的记忆内容文本
        """
        parts: list[str] = []

        memory_content = self._read_file(self.memory_path)
        if memory_content.strip():
            parts.append("## 项目记忆\n")
            parts.append(memory_content)

        user_content = self._read_file(self.user_path)
        if user_content.strip():
            parts.append("## 用户记忆\n")
            parts.append(user_content)

        return "\n".join(parts).strip()

    def build_memory_context_block(self, memory_text: str | None = None) -> str:
        """
        将记忆内容包装成 <memory-context> 围栏

        Args:
            memory_text: 记忆文本，None 时自动调用 prefetch_all

        Returns:
            str: 包装后的记忆围栏文本，无内容时返回空字符串
        """
        if memory_text is None:
            memory_text = self.prefetch_all()
        if not memory_text.strip():
            return ""
        return f"<memory-context>\n{memory_text}\n</memory-context>"

    def search(self, query: str) -> list[dict]:
        """
        搜索记忆内容（简单关键词匹配，后续可升级为向量检索）

        Args:
            query: 搜索关键词

        Returns:
            list[dict]: 匹配的记忆条目列表，每条含 file/name/excerpt
        """
        results: list[dict] = []
        for file_path, source in [
            (self.memory_path, "project"),
            (self.user_path, "user"),
        ]:
            content = self._read_file(file_path)
            if not content:
                continue
            # 按完整条目（frontmatter + 正文）匹配
            # 每条记忆格式: ---\nfrontmatter\n---\n\ncontent
            entries = re.findall(
                r"---\n(.*?)\n---\n\n(.*?)(?=\n---|\Z)",
                content,
                re.DOTALL,
            )
            for frontmatter, body in entries:
                combined = frontmatter + "\n" + body
                if query.lower() in combined.lower():
                    name_match = re.search(r"name:\s*(\S+)", frontmatter)
                    name = name_match.group(1) if name_match else "unknown"
                    excerpt = body.strip()[:200]
                    results.append({
                        "file": file_path.name,
                        "name": name,
                        "excerpt": excerpt,
                    })
        return results


# ============================================================
# Agent Tool: 记忆管理
# ============================================================

MEMORY_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "memory",
        "description": "管理长期记忆：添加、替换或删除记忆内容。"
                       "记忆会跨会话持久化保存。",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "replace", "remove", "add_user", "remove_user"],
                    "description": "操作类型：add=添加记忆, "
                                   "replace=替换记忆, remove=删除记忆, "
                                   "add_user=添加用户记忆, remove_user=删除用户记忆",
                },
                "target": {
                    "type": "string",
                    "description": "记忆名称/标识（仅 add/add_user 操作需要，建议使用 kebab-case）",
                },
                "content": {
                    "type": "string",
                    "description": "记忆内容（仅 add/add_user/replace 操作需要）",
                },
                "old_text": {
                    "type": "string",
                    "description": "要替换或删除的原始文本（仅 replace/remove 操作需要）",
                },
                "description": {
                    "type": "string",
                    "description": "记忆描述（可选，仅 add/add_user 操作使用）",
                },
            },
            "required": ["action"],
        },
    },
}


def create_memory_tool(memory_provider: FileMemoryProvider) -> dict:
    """
    创建 Agent 可调用的记忆管理工具

    将 FileMemoryProvider 的 CRUD 操作封装为标准工具格式，
    供 Agent 在运行过程中动态管理长期记忆。

    Args:
        memory_provider: FileMemoryProvider 实例

    Returns:
        dict: OpenAI 格式的工具定义 + handler
    """
    schema = dict(MEMORY_TOOL_SCHEMA)  # 深拷贝

    async def handler(action: str, **kwargs) -> str:
        """
        记忆工具处理函数

        Args:
            action: 操作类型
            **kwargs: 操作参数

        Returns:
            str: 操作结果描述
        """
        try:
            if action == "add":
                target = kwargs.get("target", "general")
                content = kwargs.get("content", "")
                description = kwargs.get("description", target)
                if memory_provider.add(target, content, description):
                    return f"已添加记忆 '{target}'"
                return f"添加记忆 '{target}' 失败"

            elif action == "replace":
                old_text = kwargs.get("old_text", "")
                content = kwargs.get("content", "")
                if memory_provider.replace(old_text, content):
                    return "记忆替换成功"
                return "记忆替换失败：未找到匹配文本"

            elif action == "remove":
                old_text = kwargs.get("old_text", "")
                if memory_provider.remove(old_text):
                    return "记忆删除成功"
                return "记忆删除失败：未找到匹配文本"

            elif action == "add_user":
                target = kwargs.get("target", "user-info")
                content = kwargs.get("content", "")
                description = kwargs.get("description", target)
                if memory_provider.add_user(target, content, description):
                    return f"已添加用户记忆 '{target}'"
                return f"添加用户记忆 '{target}' 失败"

            elif action == "remove_user":
                old_text = kwargs.get("old_text", "")
                if memory_provider.remove_user(old_text):
                    return "用户记忆删除成功"
                return "用户记忆删除失败：未找到匹配文本"

            else:
                return f"未知操作: {action}"

        except ValueError as e:
            return f"安全扫描拦截: {e}"
        except Exception as e:
            logger.exception("记忆工具执行异常")
            return f"记忆操作失败: {e}"

    # 返回 schema + handler 的组合体
    return {
        "schema": schema,
        "handler": handler,
    }
