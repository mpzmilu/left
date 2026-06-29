"""
HTTP 请求工具单元测试
===================
测试 HttpRequestTool 的各种方法、错误处理、截断逻辑。

mock httpx.AsyncClient 避免真实网络请求。
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from tools.http_client import HttpRequestTool, HAS_HTTPX


class TestHttpRequestTool:
    """HttpRequestTool 单元测试"""

    def test_basic_attributes(self):
        """工具基本属性"""
        tool = HttpRequestTool()
        assert tool.name == "http_request"
        assert "HTTP" in tool.description
        assert "url" in tool.parameters["required"]
        assert tool.parameters["properties"]["method"]["enum"] == [
            "GET", "POST", "PUT", "DELETE", "PATCH", "HEAD",
        ]

    def test_empty_url(self):
        """空 URL 返回错误"""
        tool = HttpRequestTool()

        async def run():
            result = await tool.execute(url="")
            assert "不能为空" in result
            result = await tool.execute(url="  ")
            assert "不能为空" in result
            result = await tool.execute(url="ftp://test.com")
            assert "http" in result.lower()

        import asyncio
        asyncio.run(run())

    def test_invalid_method(self):
        """不支持的方法返回错误"""
        tool = HttpRequestTool()

        async def run():
            result = await tool.execute(url="http://test.com", method="OPTIONS")
            assert "不支持" in result

        import asyncio
        asyncio.run(run())

    @pytest.mark.asyncio
    async def test_smart_truncate_short(self):
        """短文本不截断"""
        tool = HttpRequestTool()
        text = "Hello World"
        assert tool._smart_truncate(text, limit=100) == text

    @pytest.mark.asyncio
    async def test_smart_truncate_long(self):
        """长文本截断"""
        tool = HttpRequestTool()
        text = "A" * 1000
        truncated = tool._smart_truncate(text, limit=100)
        assert len(truncated) < len(text)
        assert "已截断" in truncated

    @pytest.mark.asyncio
    async def test_get_request(self):
        """GET 请求成功"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        tool = HttpRequestTool()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = '{"key": "value"}'
        mock_response.headers = {"content-type": "application/json"}
        mock_response.elapsed.total_seconds.return_value = 0.5

        mock_client = AsyncMock()
        mock_client.request.return_value = mock_response
        mock_client.__aenter__.return_value = mock_client

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(url="http://test.com/api")

        assert "200" in result
        assert "key" in result

    @pytest.mark.asyncio
    async def test_post_request(self):
        """POST 请求"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        tool = HttpRequestTool()

        mock_response = MagicMock()
        mock_response.status_code = 201
        mock_response.text = '{"id": 1}'
        mock_response.headers = {"content-type": "application/json"}
        mock_response.elapsed.total_seconds.return_value = 0.3

        mock_client = AsyncMock()
        mock_client.request.return_value = mock_response
        mock_client.__aenter__.return_value = mock_client

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(
                url="http://test.com/api",
                method="POST",
                body='{"name": "test"}',
            )

        assert "201" in result
        assert "id" in result

    @pytest.mark.asyncio
    async def test_timeout_error(self):
        """超时错误处理"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        import httpx
        tool = HttpRequestTool()

        mock_client = AsyncMock()
        mock_client.request.side_effect = httpx.TimeoutException("timeout")
        mock_client.__aenter__.return_value = mock_client

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(url="http://slow.com/api", timeout=1)

        assert "超时" in result

    @pytest.mark.asyncio
    async def test_connect_error(self):
        """连接失败错误处理"""
        if not HAS_HTTPX:
            pytest.skip("httpx 未安装")

        import httpx
        tool = HttpRequestTool()

        mock_client = AsyncMock()
        mock_client.request.side_effect = httpx.ConnectError("refused")
        mock_client.__aenter__.return_value = mock_client

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.execute(url="http://no-host.com/api")

        assert "连接失败" in result
