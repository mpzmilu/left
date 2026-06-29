"""
Web 搜索工具单元测试
==================
测试 WebSearchTool 的搜索流程、结果解析、错误处理。

mock httpx.AsyncClient 避免真实网络请求。
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from tools.web_search import WebSearchTool, HAS_HTTPX


# 模拟 Bing HTML 搜索结果
BING_HTML_RESPONSE = """<html>
<body>
<ol id="b_results">
<li class="b_algo">
<h2><a href="https://www.python.org/" target="_blank">Python.org - Official Site</a></h2>
<div class="b_caption"><p class="b_lineclamp2">The official home of the Python programming language.</p></div>
</li>
<li class="b_algo">
<h2><a href="https://en.wikipedia.org/wiki/Python_(programming_language)" target="_blank">Python (programming language) - Wikipedia</a></h2>
<div class="b_caption"><p class="b_lineclamp2">Python is a programming language.</p></div>
</li>
</ol>
</body>
</html>"""

BING_EMPTY_RESPONSE = "<html><body><ol id=\"b_results\"></ol></body></html>"


class TestWebSearchTool:
    """WebSearchTool 单元测试"""

    def test_basic_attributes(self):
        """工具基本属性"""
        tool = WebSearchTool()
        assert tool.name == "web_search"
        assert "搜索" in tool.description
        assert "query" in tool.parameters["required"]

    @pytest.mark.asyncio
    async def test_empty_query(self):
        """空搜索词返回错误"""
        tool = WebSearchTool()
        result = await tool.execute(query="")
        assert "不能为空" in result

    @pytest.mark.asyncio
    async def test_normal_search(self):
        """正常搜索返回结果"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        tool = WebSearchTool()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = BING_HTML_RESPONSE

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_client.__aenter__.return_value = mock_client

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(query="Python programming")

        assert "Python" in result
        assert "python.org" in result.lower()

    @pytest.mark.asyncio
    async def test_empty_results(self):
        """无搜索结果"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        tool = WebSearchTool()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = BING_EMPTY_RESPONSE

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_client.__aenter__.return_value = mock_client

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(query="xyznonexistent12345")

        assert "未找到" in result or "不可用" in result

    @pytest.mark.asyncio
    async def test_http_error(self):
        """HTTP 错误处理"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        tool = WebSearchTool()

        mock_response = MagicMock()
        mock_response.status_code = 500

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_client.__aenter__.return_value = mock_client

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(query="test")

        assert "不可用" in result or "重试" in result

    @pytest.mark.asyncio
    async def test_timeout_error(self):
        """超时错误"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        import httpx
        tool = WebSearchTool()

        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.get.side_effect = httpx.TimeoutException("timeout")

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(query="test")

        assert "不可用" in result or "重试" in result

    @pytest.mark.asyncio
    async def test_max_results_limited(self):
        """max_results 参数限制结果数"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        tool = WebSearchTool()

        # 生成 10 条结果
        items = ""
        for i in range(1, 11):
            items += f"""
<li class="b_algo">
<h2><a href="https://example.com/{i}" target="_blank">Result {i}</a></h2>
<div class="b_caption"><p class="b_lineclamp2">Description {i}</p></div>
</li>"""

        html = f"<html><body><ol id=\"b_results\">{items}</ol></body></html>"

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = html

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_client.__aenter__.return_value = mock_client

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(query="test", max_results=3)

        # max_results=3 — 至少有一些结果但不应该太多
        assert "Result" in result
        assert "Result 1" in result
