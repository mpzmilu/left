"""
错误分类器
=========
将 LLM API 返回的异常分类为可恢复/不可恢复错误，指导重试策略和降级行为。

分类体系：
- TRANSIENT: 临时故障，可立即重试
- RATE_LIMIT: 限流，需退避后重试
- CONTEXT_OVERFLOW: 上下文超长，需压缩后重试
- AUTH: 认证失败，不可恢复
- OVERLOADED: 服务过载，需延迟重试
- FATAL: 致命错误，不可恢复
"""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# 错误原因枚举
# ----------------------------------------------------------------

class FailoverReason(str, Enum):
    """错误原因分类"""
    TRANSIENT = "transient"
    """临时故障（网络抖动、内部错误），可直接重试"""
    RATE_LIMIT = "rate_limit"
    """限流（429/430），需退避后重试"""
    CONTEXT_OVERFLOW = "context_overflow"
    """上下文超长，需压缩或截断后重试"""
    AUTH = "auth"
    """认证/授权失败（401/403），不可重试"""
    OVERLOADED = "overloaded"
    """服务过载（529），需较长延迟后重试"""
    FATAL = "fatal"
    """致命错误（无效请求、模型不存在），不可恢复"""
    UNKNOWN = "unknown"
    """未分类错误"""


# ----------------------------------------------------------------
# 分类结果
# ----------------------------------------------------------------

@dataclass
class ClassifiedError:
    """
    分类后的错误信息

    包含错误原因、是否可重试、建议动作等。
    """
    reason: FailoverReason = FailoverReason.UNKNOWN
    """错误原因分类"""
    message: str = ""
    """原始错误消息"""
    retryable: bool = False
    """是否可重试"""
    suggested_action: str = ""
    """建议的处理动作"""
    provider: str = "unknown"
    """产生错误的 provider 名称"""
    http_status: int = 0
    """HTTP 状态码（如有）"""


# ----------------------------------------------------------------
# Provider 匹配规则
# ----------------------------------------------------------------

# (pattern, reason, retryable, action) 元组列表
# pattern 可以是字符串或编译的正则

PROVIDER_RULES: dict[str, list[tuple]] = {
    "openai": [
        # HTTP 状态码规则
        (r"\b429\b", FailoverReason.RATE_LIMIT, True, "退避重试"),
        (r"\b430\b", FailoverReason.RATE_LIMIT, True, "退避重试"),
        (r"\b401\b", FailoverReason.AUTH, False, "检查 API 密钥"),
        (r"\b403\b", FailoverReason.AUTH, False, "检查权限"),
        (r"\b529\b", FailoverReason.OVERLOADED, True, "延迟重试"),
        # 上下文超长
        (r"context_length_exceeded", FailoverReason.CONTEXT_OVERFLOW, True, "压缩上下文后重试"),
        (r"maximum context length", FailoverReason.CONTEXT_OVERFLOW, True, "压缩上下文后重试"),
        (r"too many tokens", FailoverReason.CONTEXT_OVERFLOW, True, "压缩上下文后重试"),
        # 临时错误
        (r"internal server error", FailoverReason.TRANSIENT, True, "重试"),
        (r"service unavailable", FailoverReason.OVERLOADED, True, "延迟重试"),
        (r"timeout", FailoverReason.TRANSIENT, True, "重试"),
        (r"connection error", FailoverReason.TRANSIENT, True, "重试"),
        # 致命错误
        (r"model not found", FailoverReason.FATAL, False, "检查模型名称"),
        (r"invalid_request_error", FailoverReason.FATAL, False, "检查请求参数"),
        (r"bad gateway", FailoverReason.OVERLOADED, True, "延迟重试"),
    ],
    "anthropic": [
        (r"\b529\b", FailoverReason.OVERLOADED, True, "延迟重试"),
        (r"too_many_tokens", FailoverReason.CONTEXT_OVERFLOW, True, "压缩上下文后重试"),
        (r"context_length", FailoverReason.CONTEXT_OVERFLOW, True, "压缩上下文后重试"),
        (r"rate_limit", FailoverReason.RATE_LIMIT, True, "退避重试"),
        (r"timeout", FailoverReason.TRANSIENT, True, "重试"),
        (r"auth", FailoverReason.AUTH, False, "检查 API 密钥"),
    ],
    "vllm": [
        (r"\b503\b", FailoverReason.OVERLOADED, True, "延迟重试"),
        (r"\b429\b", FailoverReason.RATE_LIMIT, True, "退避重试"),
        (r"context_length", FailoverReason.CONTEXT_OVERFLOW, True, "压缩上下文后重试"),
    ],
}

# 通用规则（不依赖 provider）
GENERIC_RULES: list[tuple] = [
    (r"\b429\b", FailoverReason.RATE_LIMIT, True, "退避重试"),
    (r"\b5\d{2}\b", FailoverReason.TRANSIENT, True, "重试"),
    (r"timeout", FailoverReason.TRANSIENT, True, "重试"),
    (r"connection", FailoverReason.TRANSIENT, True, "重试"),
    (r"context.length", FailoverReason.CONTEXT_OVERFLOW, True, "压缩后重试"),
    (r"auth", FailoverReason.AUTH, False, "检查认证"),
    (r"unauthorized", FailoverReason.AUTH, False, "检查认证"),
    (r"forbidden", FailoverReason.AUTH, False, "检查权限"),
]


# ----------------------------------------------------------------
# 分类函数
# ----------------------------------------------------------------

def classify_error(
    exception: Exception | str | Any,
    provider: str = "openai",
) -> ClassifiedError:
    """
    将异常分类为标准错误类型

    按以下优先级匹配：
    1. provider 特定规则
    2. 通用规则
    3. 回退到 UNKNOWN

    Args:
        exception: 异常对象或错误消息字符串
        provider: provider 名称（openai/anthropic/vllm 等）

    Returns:
        ClassifiedError: 分类后的错误信息
    """
    # 提取消息
    if isinstance(exception, str):
        message = exception
    elif isinstance(exception, BaseException):
        message = f"{type(exception).__name__}: {exception}"
    else:
        message = str(exception)

    # 尝试提取 HTTP 状态码
    http_status = _extract_http_status(message, exception)

    # 按 provider 匹配
    rules = PROVIDER_RULES.get(provider, []) + GENERIC_RULES

    for pattern, reason, retryable, action in rules:
        if re.search(pattern, message, re.IGNORECASE):
            logger.debug(
                "错误分类 [%s]: %s → %s (retryable=%s)",
                provider, pattern, reason.value, retryable,
            )
            return ClassifiedError(
                reason=reason,
                message=message,
                retryable=retryable,
                suggested_action=action,
                provider=provider,
                http_status=http_status,
            )

    # 回退
    logger.debug("错误未分类 [%s]: %s...", provider, message[:100])
    return ClassifiedError(
        reason=FailoverReason.UNKNOWN,
        message=message,
        retryable=True,  # UNKNOWN 默认可重试
        suggested_action="重试",
        provider=provider,
        http_status=http_status,
    )


def _extract_http_status(message: str, exception: Any = None) -> int:
    """
    从错误消息或异常对象中提取 HTTP 状态码

    Args:
        message: 错误消息
        exception: 异常对象（可选）

    Returns:
        int: HTTP 状态码，未找到返回 0
    """
    # 从异常对象提取（优先）
    if hasattr(exception, "status_code"):
        return int(getattr(exception, "status_code"))
    if hasattr(exception, "status"):
        return int(getattr(exception, "status"))

    # 从消息中提取
    match = re.search(r"\b(\d{3})\b", message)
    if match:
        code = int(match.group(1))
        if 400 <= code <= 599:
            return code

    return 0


def is_retryable(error: ClassifiedError | FailoverReason | str) -> bool:
    """
    判断错误是否可重试

    Args:
        error: 分类错误、枚举或字符串

    Returns:
        bool: 可重试返回 True
    """
    if isinstance(error, ClassifiedError):
        return error.retryable
    if isinstance(error, FailoverReason):
        return error in {
            FailoverReason.TRANSIENT,
            FailoverReason.RATE_LIMIT,
            FailoverReason.CONTEXT_OVERFLOW,
            FailoverReason.OVERLOADED,
            FailoverReason.UNKNOWN,
        }
    return True


def get_backoff_delay(error: ClassifiedError, attempt: int) -> float:
    """
    根据错误类型计算重试延迟

    Args:
        error: 分类错误
        attempt: 当前重试次数（0-based）

    Returns:
        float: 延迟秒数
    """
    base = 1.0
    if error.reason == FailoverReason.RATE_LIMIT:
        base = 5.0
    elif error.reason == FailoverReason.OVERLOADED:
        base = 10.0
    elif error.reason == FailoverReason.TRANSIENT:
        base = 1.0
    # 指数退避
    return base * (2 ** attempt)
