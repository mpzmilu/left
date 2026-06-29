"""
Web 搜索工具
===========
支持两种搜索后端：

1. Bing HTML 搜索（默认，国内可访问，免费，无需 API Key）
   — 爬取 cn.bing.com 搜索结果，返回标题、URL、摘要
2. 自定义搜索后端
   — 设置 SEARCH_API_URL 和 SEARCH_API_KEY 环境变量切换为
     其他搜索引擎（如 SerpAPI、Bing API、Google 等）

用法:
    tool = WebSearchTool()
    result = await tool.execute(query="最新 AI 新闻")
"""

import logging
import os
import re
from typing import Any

from tools.base import BaseTool

logger = logging.getLogger(__name__)

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

# 搜索后端配置
SEARCH_URL = os.environ.get("SEARCH_API_URL", "")  # 自定义 API（可选）
SEARCH_KEY = os.environ.get("SEARCH_API_KEY", "")

# Bing 搜索（默认，国内可访问，免费，无需 API Key）
BING_HTML = "https://cn.bing.com/search"


class WebSearchTool(BaseTool):
    """搜索互联网并返回结果"""

    name = "web_search"
    description = (
        "搜索互联网，返回标题、URL 和摘要列表。"
        "使用 Bing 搜索（国内可访问，无需 API Key）。"
        "适合查询最新信息、查找文档、搜集资料。"
        "可通过设置 SEARCH_API_URL 环境变量切换为自定义搜索后端。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词",
            },
            "max_results": {
                "type": "integer",
                "description": "最大返回结果数（默认 5，最大 10）",
            },
        },
        "required": ["query"],
    }

    async def execute(self, query: str, max_results: int = 5) -> str:
        """执行 web 搜索"""
        if not query or not query.strip():
            return "搜索关键词不能为空"
        if not HAS_HTTPX:
            return "错误: httpx 未安装，请执行 pip install httpx"

        max_results = min(max(max_results, 1), 10)
        query = query.strip()

        # 1. 使用自定义搜索后端（如 SerpAPI / Bing API / Google）
        if SEARCH_URL:
            return await self._search_custom(query, max_results)

        # 2. 默认：Bing HTML 搜索（免费，无需 API Key）
        result = await self._search_bing_html(query, max_results)
        if result and "未找到" not in result:
            return result

        return "搜索服务暂时不可用，请稍后重试。"

    # ----------------------------------------------------------------
    # 后端 1: 自定义搜索 API
    # ----------------------------------------------------------------

    async def _search_custom(self, query: str, max_results: int) -> str:
        """使用自定义搜索后端"""
        try:
            params: dict[str, Any] = {"q": query, "max_results": max_results}
            headers: dict[str, str] = {}
            if SEARCH_KEY:
                headers["Authorization"] = f"Bearer {SEARCH_KEY}"

            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(SEARCH_URL, params=params, headers=headers)

            if resp.status_code != 200:
                return f"搜索失败: HTTP {resp.status_code}"

            data = resp.json()
            results = data.get("results", data.get("items", []))
            if not results:
                return "未找到搜索结果。"

            lines: list[str] = []
            for i, item in enumerate(results[:max_results], 1):
                title = item.get("title", item.get("name", "无标题"))
                url = item.get("url", item.get("link", ""))
                snippet = item.get("snippet", item.get("description", ""))
                lines.append(f"{i}. [{title}]({url})")
                if snippet:
                    lines.append(f"   {snippet[:300]}")
                    lines.append("")
            return "\n".join(lines)

        except httpx.TimeoutException:
            return "搜索超时（15s），请稍后重试"
        except httpx.ConnectError:
            return f"无法连接到搜索服务: {SEARCH_URL}\n请检查网络配置"
        except Exception as e:
            logger.warning("自定义搜索失败: %s", e)
            return f"搜索失败: {e}"

    # ----------------------------------------------------------------
    # 后端 2: Bing HTML 搜索（默认，国内可访问，免费）
    # ----------------------------------------------------------------

    async def _search_bing_html(self, query: str, max_results: int) -> str:
        """Bing HTML 页面搜索"""
        try:
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            }

            async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
                resp = await client.get(
                    BING_HTML,
                    params={"q": query, "setlang": "zh-Hans"},
                    headers=headers,
                )

            if resp.status_code != 200:
                return ""

            html = resp.text
            results: list[tuple[str, str, str]] = []

            # 提取所有 b_algo 结果块
            algo_blocks = re.findall(
                r'<li class="b_algo[^"]*"(.*?)</li>\s*',
                html, re.DOTALL,
            )

            for block in algo_blocks[:max_results]:
                # 标题 + URL
                title_url_match = re.search(
                    r'<h2><a[^>]*href="(https?://[^"]+)"[^>]*>(.*?)</a></h2>',
                    block, re.DOTALL,
                )
                if not title_url_match:
                    continue

                url = title_url_match.group(1)
                title = re.sub(r"<[^>]+>", "", title_url_match.group(2)).strip()

                # 摘要
                snippet = ""
                snippet_match = re.search(
                    r'<p[^>]*class="b_lineclamp2[^"]*"[^>]*>(.*?)</p>',
                    block, re.DOTALL,
                )
                if snippet_match:
                    snippet = re.sub(r"<[^>]+>", "", snippet_match.group(1)).strip()
                else:
                    # 备用：b_caption 下的 p
                    cap_match = re.search(
                        r'<div class="b_caption[^"]*"[^>]*>.*?<p[^>]*>(.*?)</p>',
                        block, re.DOTALL,
                    )
                    if cap_match:
                        snippet = re.sub(r"<[^>]+>", "", cap_match.group(1)).strip()

                if title or url:
                    results.append((title, url, snippet))

            # 备用提取：span 容器（部分新版 Bing 结构）
            if not results:
                all_links = re.findall(
                    r'<h2><a[^>]*href="(https?://[^"]+)"[^>]*>(.*?)</a></h2>',
                    html, re.DOTALL,
                )
                for i, (url, title_html) in enumerate(all_links[:max_results]):
                    title = re.sub(r"<[^>]+>", "", title_html).strip()
                    results.append((title, url, ""))

            if not results:
                return "未找到搜索结果。"

            lines: list[str] = []
            for i, (title, url, snippet) in enumerate(results[:max_results], 1):
                lines.append(f"{i}. [{title}]({url})")
                if snippet:
                    lines.append(f"   {snippet[:300]}")
                lines.append("")
            return "\n".join(lines)

        except (httpx.TimeoutException, httpx.ConnectError):
            return ""  # 静默回退
        except Exception as e:
            logger.debug("Bing 搜索失败: %s", e)
            return ""


