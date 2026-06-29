"""
流式输出清洗器
=============
在流式输出场景中过滤敏感内容（如 <memory-context> 围栏），
支持跨 delta 边界的模式匹配。

核心能力：
- 逐块过滤围栏标签内容
- 使用缓冲区处理跨 chunk 边界
- 状态机追踪围栏开/闭状态
"""

import logging
import re

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 围栏检测模式
# ----------------------------------------------------------------

# 围栏标签集合（用于分块检测）
FENCE_TAGS = {
    "memory-context",
    "compressed-summary",
    "pending-todo",
}

# 开标签前缀
OPEN_PREFIX_RE = re.compile(r"<(" + "|".join(FENCE_TAGS) + r")[^>]*>$", re.IGNORECASE)

# 闭标签前缀
CLOSE_PREFIX_RE = re.compile(r"</(" + "|".join(FENCE_TAGS) + r")>$", re.IGNORECASE)

# 开标签起始（可能被截断）
OPEN_START_RE = re.compile(r"<(" + "|".join(FENCE_TAGS) + r")", re.IGNORECASE)

# 闭标签起始
CLOSE_START_RE = re.compile(r"</(" + "|".join(FENCE_TAGS) + r")", re.IGNORECASE)


class StreamingContextScrubber:
    """
    流式上下文清洗器

    逐块过滤流式输出中的围栏标签内容。
    使用缓冲区处理跨 delta 边界的截断标签。

    Usage:
        scrubber = StreamingContextScrubber()
        for chunk in stream:
            clean = scrubber.feed(chunk)
            if clean:
                print(clean, end="")
    """

    def __init__(self):
        self.buffer: str = ""
        """跨 chunk 的缓冲文本"""
        self.in_fence: bool = False
        """是否处于围栏内部"""
        self._open_tag: str = ""
        """当前打开的标签名"""
        self._stats: dict = {"filtered_chars": 0, "fence_count": 0}

    # ----------------------------------------------------------------
    # 主处理
    # ----------------------------------------------------------------

    def feed(self, text: str) -> str:
        """
        处理一个文本块，返回清洗后的内容

        处理逻辑：
        1. 将文本追加到缓冲区
        2. 从缓冲区提取完整的清洗内容
        3. 检测围栏边界

        Args:
            text: 输入的文本块

        Returns:
            str: 清洗后的文本（可能为空字符串）
        """
        if not text:
            return ""

        self.buffer += text
        return self._process_buffer()

    def flush(self) -> str:
        """
        刷新缓冲区，返回剩余内容

        在流结束时调用，确保所有缓冲内容被处理。

        Returns:
            str: 剩余的可输出内容
        """
        remaining = self.buffer
        self.buffer = ""
        # 如果仍在围栏内，丢弃剩余内容
        if self.in_fence:
            self._stats["filtered_chars"] += len(remaining)
            return ""
        return remaining

    # ----------------------------------------------------------------
    # 状态
    # ----------------------------------------------------------------

    @property
    def stats(self) -> dict:
        """返回清洗统计信息"""
        return dict(self._stats)

    def reset(self) -> None:
        """重置清洗器状态"""
        self.buffer = ""
        self.in_fence = False
        self._open_tag = ""
        self._stats = {"filtered_chars": 0, "fence_count": 0}

    # ----------------------------------------------------------------
    # 内部处理
    # ----------------------------------------------------------------

    def _process_buffer(self) -> str:
        """
        处理缓冲区，返回可输出的内容

        循环处理直到缓冲区稳定（无更多围栏转换）。
        状态机：
        - 普通模式: 输出内容直到遇到开标签
        - 围栏模式: 丢弃内容直到遇到闭标签

        Returns:
            str: 清洗后的内容
        """
        output_parts: list[str] = []

        # 循环处理直到缓冲区消耗完毕
        while True:
            working = self.buffer
            self.buffer = ""

            if not working:
                break

            if self.in_fence:
                processed, remaining, closed = self._find_close_tag(working)
                self._stats["filtered_chars"] += processed
                if closed:
                    self.in_fence = False
                    self._open_tag = ""
                    self._stats["fence_count"] += 1
                    self.buffer = remaining or ""
                    # 继续循环处理围栏后的内容
                    continue
                else:
                    self._stats["filtered_chars"] += len(working)
                    self.buffer = remaining or ""
                    break
            else:
                output, remaining, is_partial = self._find_and_split(working)
                output_parts.append(output)
                if remaining:
                    self.buffer = remaining or ""
                    # 检测到完整围栏开标签（进入围栏模式），继续处理
                    if self.in_fence:
                        continue
                    # 检测到不完整标签（如跨 chunk 的 <memory-con），
                    # 且 output 非空（标签前有内容可输出）
                    if is_partial and output:
                        break
                self.buffer = ""
                break

        return "".join(output_parts)

    def _find_close_tag(self, text: str) -> tuple[int, str, bool]:
        """
        在文本中查找围栏闭标签

        Args:
            text: 待搜索文本

        Returns:
            tuple: (已过滤字符数, 剩余文本, 是否找到)
        """
        # 尝试匹配完整闭标签
        for tag in FENCE_TAGS:
            close_full = f"</{tag}>"
            if close_full in text:
                idx = text.index(close_full)
                filtered = idx + len(close_full)
                remaining = text[filtered:]
                return filtered, remaining, True

        # 检查是否以闭标签起始结束（可能跨 chunk）
        for tag in FENCE_TAGS:
            close_partial = f"</{tag}"
            if text.rstrip().endswith(close_partial):
                return 0, text, False
            # 也检查部分匹配：文本末尾可能是跨 chunk 的闭标签部分
            # （如 </memory-con 而不是完整的 </memory-context>）
            for i in range(3, len(close_partial)):
                prefix = close_partial[:i]
                if text.rstrip().endswith(prefix):
                    # 可能是跨 chunk 的闭标签，保留在缓冲区
                    return 0, text, False

        # 未找到闭标签，全部过滤
        return len(text), "", False

    def _find_and_split(self, text: str) -> tuple[str, str, bool]:
        """
        在文本中查找开标签并分割

        Returns:
            tuple: (开标签前的输出内容, 开标签及之后的剩余内容, 是否检测到不完整标签)
        """
        # ----- 1. 查找完整的开标签 -----
        for tag in FENCE_TAGS:
            open_full = f"<{tag}>"
            if open_full in text:
                idx = text.index(open_full)
                output = text[:idx]
                remaining = text[idx:]
                self.in_fence = True
                self._open_tag = tag
                self._stats["fence_count"] += 1
                return output, remaining, False

        # ----- 2. 检查文本末尾是否有跨 chunk 的不完整标签 -----
        last_lt = text.rfind("<")
        if last_lt >= 0:
            after_lt = text[last_lt:]
            for tag in FENCE_TAGS:
                open_tag = f"<{tag}>"
                if open_tag.startswith(after_lt):
                    output = text[:last_lt]
                    remaining = text[last_lt:]
                    return output, remaining, True  # 标记为不完整
                if tag.startswith(after_lt[1:]):
                    output = text[:last_lt]
                    remaining = text[last_lt:]
                    return output, remaining, True  # 标记为不完整

        # ----- 3. 无围栏内容，全部输出 -----
        return text, "", False
