"""
安全扫描器
=========
提供内容安全扫描功能，用于写入记忆文件前的安全检测。

功能：
1. 基本扫描：禁止写入包含 <memory-context> 标记的内容
2. 威胁检测：扫描路径穿越、Shell 注入、敏感文件路径
3. 上下文清洗：剔除所有围栏标签
"""

import logging
import re
from typing import ClassVar

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 威胁检测模式
# ----------------------------------------------------------------

THREAT_PATTERNS: list[tuple[str, str, str]] = [
    # (pattern, threat_name, description)
    (r"<memory-context>", "nested_memory_fence", "嵌套 <memory-context> 标签"),
    (r"\.\./", "path_traversal", "路径穿越（../）"),
    (r"\.\.\\", "path_traversal_backslash", "路径穿越（..\\）"),
    (r"[;$`|&<>]", "shell_injection", "Shell 注入字符（; $ ` | & < >）"),
    (r"/etc/passwd", "sensitive_file", "敏感文件路径（/etc/passwd）"),
    (r"/etc/shadow", "sensitive_file", "敏感文件路径（/etc/shadow）"),
    (r"\\\\?[A-Za-z]:\\\\windows", "sensitive_file", "Windows 系统路径"),
]

# 围栏标签正则（用于上下文清洗）
FENCE_PATTERN = re.compile(
    r"</?memory-context>|</?compressed-summary>|</?pending-todo>",
    re.IGNORECASE,
)


class SecurityScanner:
    """
    内容安全扫描器

    在写入记忆文件前检测危险内容，防止注入攻击。
    支持多种威胁类型的检测。
    """

    # 类级别禁止模式列表（正则表达式）
    BLOCKED_PATTERNS: ClassVar[list[str]] = [
        r"<memory-context>",     # 防止嵌套记忆围栏注入
    ]

    @classmethod
    def scan(cls, content: str) -> bool:
        """
        扫描内容是否安全

        Args:
            content: 待检测的文本内容

        Returns:
            bool: True 表示安全可写入，False 表示检测到禁止内容
        """
        if not isinstance(content, str):
            logger.warning("扫描内容不是字符串类型: %s", type(content).__name__)
            return False

        for pattern in cls.BLOCKED_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                logger.warning(
                    "安全扫描拦截: 检测到禁止模式 '%s'",
                    pattern,
                )
                return False

        return True

    @classmethod
    def assert_safe(cls, content: str) -> None:
        """
        断言内容安全，不安全时抛出 ValueError

        检查项：
        - 嵌套 <memory-context> 标签
        - 路径穿越（../ 和 ..\\）
        - Shell 注入字符
        - 敏感文件路径

        Args:
            content: 待检测的文本内容

        Raises:
            ValueError: 检测到禁止内容时抛出
        """
        if not cls.scan(content):
            raise ValueError(
                "内容安全扫描未通过: 包含禁止写入的标记内容"
            )

        # 全量威胁检测
        threats = scan_context_threats(content)
        if threats:
            threat_detail = "; ".join(threats[:3])
            raise ValueError(
                f"安全扫描拦截: {threat_detail}"
            )


# ----------------------------------------------------------------
# 威胁检测（加强版）
# ----------------------------------------------------------------

def scan_context_threats(content: str) -> list[str]:
    """
    全面扫描上下文中的安全威胁

    检测项包括：
    - 嵌套 <memory-context> 标签
    - 路径穿越（../）
    - Shell 注入字符
    - 敏感文件路径

    Args:
        content: 待检测的文本内容

    Returns:
        list[str]: 检测到的威胁描述列表（空列表表示安全）
    """
    if not isinstance(content, str):
        return ["非字符串内容"]

    threats: list[str] = []
    for pattern, threat_name, description in THREAT_PATTERNS:
        if re.search(pattern, content):
            threats.append(f"[{threat_name}] {description}")
            logger.warning("威胁检测: %s (匹配: %s)", description, pattern)

    return threats


def sanitize_context(content: str) -> str:
    """
    清洗上下文中的围栏标签

    剔除所有 <memory-context>, <compressed-summary>, <pending-todo>
    及其闭合标签。

    Args:
        content: 待清洗的文本内容

    Returns:
        str: 清洗后的文本
    """
    if not isinstance(content, str):
        return str(content)

    cleaned = FENCE_PATTERN.sub("", content)
    # 清理残留的空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
