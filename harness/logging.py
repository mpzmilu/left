"""
结构化日志
=========
JSON 格式日志 + Trace ID 支持，用于生产环境排障。

用法:
    from harness.logging import get_logger, TraceContext

    logger = get_logger(__name__)
    TraceContext.set("req_abc123")
    logger.info("任务开始", extra={"task": "deploy"})

环境变量:
    LOG_FORMAT=json   启用 JSON 格式（默认 text）
    LOG_LEVEL=DEBUG   设置日志级别
"""

import json
import logging
import logging.handlers
import os
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# ---- Trace ID 上下文 ----
_trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")


class TraceContext:
    """Trace ID 上下文管理"""

    @staticmethod
    def get() -> str:
        return _trace_id_var.get()

    @staticmethod
    def set(trace_id: str | None = None) -> str:
        tid = trace_id or uuid.uuid4().hex[:12]
        _trace_id_var.set(tid)
        return tid

    @staticmethod
    def reset() -> None:
        _trace_id_var.set("")


# ---- JSON 格式化器 ----

class JsonFormatter(logging.Formatter):
    """
    JSON 日志格式化器

    每行输出一个 JSON 对象，包含：
    - timestamp: ISO 8601
    - level: 日志级别
    - logger: Logger 名称
    - message: 日志消息
    - trace_id: 追踪 ID（如有）
    - extra: 额外字段
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
        }

        # Trace ID
        trace_id = _trace_id_var.get()
        if trace_id:
            log_entry["trace_id"] = trace_id

        # Exception info
        if record.exc_info and record.exc_info[0]:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
            }

        # Extra fields from logging call
        extra = getattr(record, "extra_fields", None)
        if extra:
            log_entry["extra"] = extra

        return json.dumps(log_entry, ensure_ascii=False, default=str)


class ExtraAdapter(logging.LoggerAdapter):
    """
    LoggerAdapter 扩展，支持 extra 关键字参数

    用法:
        logger.info("消息", extra={"key": "value"})
    """

    def process(self, msg: str, kwargs: dict) -> tuple[str, dict]:
        extra = kwargs.pop("extra", None)
        if extra:
            if "extra" not in kwargs:
                kwargs["extra"] = {}
            kwargs["extra"]["extra_fields"] = extra
        return msg, kwargs


# ---- 工厂函数 ----

_LOG_FORMAT = os.environ.get("LOG_FORMAT", "text")
_LOG_LEVEL = os.environ.get("LOG_LEVEL", "")


def setup_logging() -> None:
    """配置全局日志（应在应用启动时调用一次）"""
    level = (_LOG_LEVEL or logging.getLevelName(logging.INFO)).upper()
    numeric_level = getattr(logging, level, logging.INFO)

    root = logging.getLogger()
    root.setLevel(numeric_level)

    # 清除已有 handler
    for handler in root.handlers[:]:
        root.removeHandler(handler)

    # 创建新 handler
    handler = logging.StreamHandler()
    handler.setLevel(numeric_level)

    if _LOG_FORMAT == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))

    root.addHandler(handler)


def get_logger(name: str) -> logging.LoggerAdapter:
    """
    获取支持 trace_id 和结构化 extra 的 Logger

    用法:
        logger = get_logger(__name__)
        logger.info("消息", extra={"key": "value"})
        logger.error("失败", extra={"task_id": "xxx"})
    """
    logger = logging.getLogger(name)
    return ExtraAdapter(logger, {})
