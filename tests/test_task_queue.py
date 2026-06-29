"""
后台任务队列单元测试
==================
测试 TaskQueueManager 的 submit/get_status/list/cancel 操作。
"""

import asyncio
import time
import pytest

from tools.task_queue import TaskQueueManager, create_task_queue_tools


class TestTaskQueueManager:
    """TaskQueueManager 单元测试"""

    @pytest.mark.asyncio
    async def test_submit_and_complete(self):
        """提交任务并等待完成"""
        queue = TaskQueueManager()
        try:
            task_id = await queue.submit("echo hello")
            assert task_id.startswith("task_")
            await asyncio.sleep(0.3)
            status = await queue.get_status(task_id)
            assert status is not None
            assert status["status"] in ("completed", "running")
            assert "hello" in status.get("output", "")
        finally:
            await queue.shutdown()

    @pytest.mark.asyncio
    async def test_list_tasks(self):
        """列出任务"""
        queue = TaskQueueManager()
        try:
            await queue.submit("echo task1")
            await queue.submit("echo task2")
            await asyncio.sleep(0.3)
            tasks = await queue.list_tasks()
            assert len(tasks) >= 2
        finally:
            await queue.shutdown()

    @pytest.mark.asyncio
    async def test_cancel_pending(self):
        """取消正在运行的任务"""
        import sys
        queue = TaskQueueManager()
        try:
            long_cmd = "ping -n 3 127.0.0.1" if sys.platform == "win32" else "sleep 3"
            task_id = await queue.submit(long_cmd)
            await asyncio.sleep(0.3)
            cancelled = await queue.cancel(task_id)
            assert cancelled is True
            await asyncio.sleep(0.2)
            status = await queue.get_status(task_id)
            assert status is not None
            assert status["status"] == "cancelled"
        finally:
            await queue.shutdown()

    @pytest.mark.asyncio
    async def test_cancel_nonexistent(self):
        """取消不存在的任务"""
        queue = TaskQueueManager()
        cancelled = await queue.cancel("task_nonexistent")
        assert cancelled is False
        await queue.shutdown()

    @pytest.mark.asyncio
    async def test_get_status_nonexistent(self):
        """查询不存在的任务"""
        queue = TaskQueueManager()
        status = await queue.get_status("task_nonexistent")
        assert status is None
        await queue.shutdown()

    @pytest.mark.asyncio
    async def test_empty_list(self):
        """空队列"""
        queue = TaskQueueManager()
        tasks = await queue.list_tasks()
        assert tasks == []
        await queue.shutdown()

    @pytest.mark.asyncio
    async def test_count_property(self):
        """count 属性"""
        queue = TaskQueueManager()
        try:
            assert queue.count == 0
            await queue.submit("echo test")
            assert queue.count == 1
        finally:
            await queue.shutdown()


class TestTaskQueueTools:
    """工具创建和基本功能测试（不启动真实子进程）"""

    def test_create_tools(self):
        """创建 4 个工具"""
        queue = TaskQueueManager()
        tools = create_task_queue_tools(queue)
        assert len(tools) == 4
        names = [t.name for t in tools]
        assert "submit_task" in names
        assert "list_tasks" in names
        assert "get_task_status" in names
        assert "cancel_task" in names

    def test_submit_tool_schema(self):
        """submit_task 参数"""
        queue = TaskQueueManager()
        tools = create_task_queue_tools(queue)
        submit_tool = [t for t in tools if t.name == "submit_task"][0]
        assert submit_tool.name == "submit_task"
        assert "command" in submit_tool.parameters["required"]
        assert submit_tool.parameters["properties"]["timeout"]["type"] == "integer"

    def test_list_tasks_tool_schema(self):
        """list_tasks 参数"""
        queue = TaskQueueManager()
        tools = create_task_queue_tools(queue)
        list_tool = [t for t in tools if t.name == "list_tasks"][0]
        assert list_tool.name == "list_tasks"

    def test_get_status_tool_schema(self):
        """get_task_status 参数"""
        queue = TaskQueueManager()
        tools = create_task_queue_tools(queue)
        status_tool = [t for t in tools if t.name == "get_task_status"][0]
        assert status_tool.name == "get_task_status"
        assert "task_id" in status_tool.parameters["required"]

    def test_cancel_tool_schema(self):
        """cancel_task 参数"""
        queue = TaskQueueManager()
        tools = create_task_queue_tools(queue)
        cancel_tool = [t for t in tools if t.name == "cancel_task"][0]
        assert cancel_tool.name == "cancel_task"
        assert "task_id" in cancel_tool.parameters["required"]
