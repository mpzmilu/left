"""
HTTP 请求工具
============
支持 GET/POST/PUT/DELETE/PATCH/HEAD 方法。
使用 httpx.AsyncClient 实现异步 HTTP 请求。

用法:
    tool = HttpRequestTool()
    result = await tool.execute(url="https://api.example.com/data")
"""

import json as json_module
import logging
from typing import Any

from tools.base import BaseTool

logger = logging.getLogger(__name__)

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False


class HttpRequestTool(BaseTool):
    """向外部服务发送 HTTP 请求"""

    name = "http_request"
    description = "向外部服务发送 HTTP 请求，支持 GET/POST/PUT/DELETE/PATCH/HEAD 方法。适合调 REST API、抓取网页内容。"
    parameters = {
        "type": "object",
        "properties": {
            "method": {
                "type": "string",
                "enum": ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"],
                "description": "HTTP 方法（默认 GET）",
            },
            "url": {
                "type": "string",
                "description": "请求 URL",
            },
            "headers": {
                "type": "object",
                "description": "自定义请求头（可选），如 {\"Authorization\": \"Bearer xxx\"}",
                "additionalProperties": {"type": "string"},
            },
            "body": {
                "type": "string",
                "description": "请求体（仅 POST/PUT/PATCH 需要）。如果是 JSON 请传序列化后的字符串",
            },
            "params": {
                "type": "object",
                "description": "URL 查询参数（可选），如 {\"page\": \"1\", \"limit\": \"10\"}",
                "additionalProperties": {"type": "string"},
            },
            "timeout": {
                "type": "integer",
                "description": "超时秒数（默认 30）",
            },
        },
        "required": ["url"],
    }

    @staticmethod
    def _smart_truncate(text: str, limit: int = 8000) -> str:
        """智能截断长文本，保留头部和尾部"""
        if len(text) <= limit:
            return text
        half = limit // 2
        return (
            text[:half]
            + f"\n...（中间 {len(text) - limit} 字符已截断）...\n"
            + text[-half:]
        )

    async def execute(
        self,
        url: str,
        method: str = "GET",
        headers: dict | None = None,
        body: str | None = None,
        params: dict | None = None,
        timeout: int = 30,
    ) -> str:
        """执行 HTTP 请求"""
        if not url:
            return "错误: URL 不能为空"

        url = url.strip()
        if not url:
            return "错误: URL 不能为空"
        if not url.startswith(("http://", "https://")):
            return f"错误: URL 缺少协议头，请以 http:// 或 https:// 开头: {url}"

        if not HAS_HTTPX:
            return "错误: httpx 未安装，请执行 pip install httpx"

        method_upper = method.upper()
        valid_methods = ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD")
        if method_upper not in valid_methods:
            return f"错误: 不支持的方法 '{method}'，支持: {', '.join(valid_methods)}"

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                request_kwargs: dict[str, Any] = {
                    "url": url,
                    "headers": headers,
                    "params": params,
                }

                if method_upper in ("POST", "PUT", "PATCH") and body:
                    request_kwargs["content"] = body
                    # 如果 body 是 JSON 字符串且未设 Content-Type，自动添加
                    if headers is None or "Content-Type" not in headers:
                        try:
                            json_module.loads(body)
                            if request_kwargs.get("headers") is None:
                                request_kwargs["headers"] = {}
                            request_kwargs["headers"].setdefault(
                                "Content-Type", "application/json"
                            )
                        except (json_module.JSONDecodeError, TypeError):
                            pass

                response = await client.request(method_upper, **request_kwargs)

                # 构建返回
                resp_body = response.text
                content_type = response.headers.get("content-type", "")
                # 如果是 JSON，尝试格式化输出
                if "json" in content_type:
                    try:
                        parsed = response.json()
                        resp_body = json_module.dumps(parsed, ensure_ascii=False, indent=2)
                    except Exception:
                        pass

                lines = [
                    f"状态码: {response.status_code}",
                    f"耗时: {response.elapsed.total_seconds():.1f}s",
                    f"响应体:",
                    self._smart_truncate(resp_body),
                ]

                # HEAD 请求不显示 body
                if method_upper == "HEAD":
                    lines = [
                        f"状态码: {response.status_code}",
                        f"响应头: {dict(response.headers)}",
                    ]

                return "\n".join(lines)

        except httpx.TimeoutException:
            return f"请求超时（{timeout}s）"
        except httpx.ConnectError:
            return f"连接失败: {url}"
        except httpx.HTTPStatusError as e:
            return f"HTTP 错误 {e.response.status_code}: {e.response.text[:2000]}"
        except httpx.HTTPError as e:
            return f"HTTP 请求失败: {e}"
        except Exception as e:
            return f"请求失败: {e}"
