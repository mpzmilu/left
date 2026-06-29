"""
后台任务队列
===========
支持提交后台 bash 任务、查询状态、列出任务、取消任务。

使用 asyncio.create_task 在后台运行，不阻塞主流程。
任务生命周期: pending → running → completed / failed / cancelled

用法:
    queue = TaskQueueManager()
    task_id = await queue.submit("sleep 5 && echo done")
    status = await queue.get_status(task_id)
"""

import asyncio
import logging
import time
import uuid
from typing import Any

from tools.base import BaseTool

logger = logging.getLogger(__name__)


class TaskQueueManager:
    """
    后台任务队列管理器。

    任务存储在内存 dict 中。可通过 submit/get_status/list/cancel 操作。
    """

    MAX_COMPLETED_TASKS = 200
    """已完成/失败/取消的任务最大保留数，超限时自动清理最旧的"""

    def __init__(self):
        self._tasks: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    async def submit(self, command: str, timeout: int = 300) -> str:
        """提交一个 bash 命令作为后台任务，返回任务 ID"""
        task_id = f"task_{uuid.uuid4().hex[:8]}"
        async with self._lock:
            self._tasks[task_id] = {
                "id": task_id,
                "command": command,
                "status": "pending",
                "output": "",
                "created_at": time.time(),
                "completed_at": None,
            }

        # 后台执行
        task = asyncio.create_task(self._run_task(task_id, command, timeout))
        # 保存 task 引用以便清理
        async with self._lock:
            self._tasks[task_id]["_task"] = task
        return task_id

    async def shutdown(self) -> None:
        """关闭队列，清理所有后台任务和子进程"""
        async with self._lock:
            tasks = list(self._tasks.values())
        for t in tasks:
            # kill 子进程
            proc = t.get("_proc")
            if proc:
                try:
                    proc.kill()
                except Exception:
                    pass
            # 取消后台 asyncio task
            bg_task = t.get("_task")
            if bg_task and not bg_task.done():
                bg_task.cancel()
                try:
                    await bg_task
                except (asyncio.CancelledError, Exception):
                    pass

    async def _run_task(self, task_id: str, command: str, timeout: int) -> None:
        """后台执行任务"""
        proc = None
        try:
            async with self._lock:
                if self._tasks.get(task_id, {}).get("status") == "cancelled":
                    return
                self._tasks[task_id]["status"] = "running"

            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            # 保存进程引用，以便取消时 kill
            async with self._lock:
                if self._tasks.get(task_id, {}).get("status") == "cancelled":
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    return
                self._tasks[task_id]["_proc"] = proc

            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
                async with self._lock:
                    self._tasks[task_id].update({
                        "status": "failed",
                        "output": f"任务超时（{timeout}s）",
                        "completed_at": time.time(),
                    })
                return

            # 检查是否在执行过程中被取消
            async with self._lock:
                if self._tasks.get(task_id, {}).get("status") == "cancelled":
                    return

            output = ""
            if stdout:
                output += stdout.decode("utf-8", errors="replace")
            if stderr and stderr.strip():
                output += f"\n[stderr]\n{stderr.decode('utf-8', errors='replace')}"
            status = "completed" if proc.returncode == 0 else "failed"
            if not output and proc.returncode != 0:
                output = f"命令退出码 {proc.returncode}，无输出"

            async with self._lock:
                self._tasks[task_id].update({
                    "status": status,
                    "output": output,
                    "completed_at": time.time(),
                })
        except Exception as e:
            async with self._lock:
                self._tasks[task_id].update({
                    "status": "failed",
                    "output": f"任务执行异常: {e}",
                    "completed_at": time.time(),
                })

        # 任务结束后清理已完成的任务，防止内存无限增长
        self._cleanup_completed()

    def _cleanup_completed(self) -> None:
        """
        清理已完成/失败/取消的任务，保留最近 MAX_COMPLETED_TASKS 个。

        仅清理终端状态的任务，不清理 pending/running 的任务。
        """
        terminal = [t for t in self._tasks.values()
                    if t["status"] in ("completed", "failed", "cancelled")]
        if len(terminal) <= self.MAX_COMPLETED_TASKS:
            return
        # 按完成时间排序，删除最旧的
        terminal.sort(key=lambda t: t.get("completed_at") or 0)
        to_remove = terminal[:-self.MAX_COMPLETED_TASKS]
        for t in to_remove:
            self._tasks.pop(t["id"], None)

    async def get_status(self, task_id: str) -> dict[str, Any] | None:
        """获取任务状态"""
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            return dict(task)

    async def list_tasks(self) -> list[dict[str, Any]]:
        """列出所有任务（摘要信息）"""
        async with self._lock:
            return [
                {
                    "id": t["id"],
                    "command": t["command"][:80],
                    "status": t["status"],
                    "created_at": t["created_at"],
                    "completed_at": t["completed_at"],
                }
                for t in self._tasks.values()
            ]

    async def cancel(self, task_id: str) -> bool:
        """取消任务（仅可取消 pending/running 状态的任务）"""
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            if task["status"] in ("pending", "running"):
                task["status"] = "cancelled"
                task["completed_at"] = time.time()
                task["output"] = "任务已被取消"
                # kill 正在运行的子进程
                proc = task.get("_proc")
                if proc:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                return True
            return False

    @property
    def count(self) -> int:
        """当前任务总数"""
        return len(self._tasks)


# ----------------------------------------------------------------
# 4 个 BaseTool 工具
# ----------------------------------------------------------------


def create_task_queue_tools(queue: TaskQueueManager) -> list[BaseTool]:
    """创建后台任务相关的 4 个工具"""

    class SubmitTaskTool(BaseTool):
        """提交后台任务"""
        name = "submit_task"
        description = "提交一个后台任务（bash 命令），返回任务 ID，可后续查询进度"
        parameters = {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "要后台执行的 Shell 命令",
                },
                "timeout": {
                    "type": "integer",
                    "description": "超时秒数（默认 300，最大 3600）",
                },
            },
            "required": ["command"],
        }

        async def execute(self, command: str, timeout: int = 300) -> str:
            if not command or not command.strip():
                return "错误: 命令不能为空"
            timeout = min(max(timeout, 1), 3600)
            task_id = await queue.submit(command.strip(), timeout)
            return (
                f"任务已提交\n"
                f"  ID: {task_id}\n"
                f"  命令: {command.strip()[:100]}\n"
                f"  使用 get_task_status('{task_id}') 查看进度"
            )

    class ListTasksTool(BaseTool):
        """列出后台任务"""
        name = "list_tasks"
        description = "列出所有后台任务及其状态"
        parameters = {
            "type": "object",
            "properties": {},
        }

        async def execute(self) -> str:
            tasks = await queue.list_tasks()
            if not tasks:
                return "当前无后台任务。"
            lines = [f"后台任务（共 {len(tasks)} 个）:", ""]
            for t in tasks:
                status_icon = {
                    "pending": " [P] ", "running": " [R] ",
                    "completed": " [OK] ", "failed": " [X] ", "cancelled": " [C] ",
                }.get(t["status"], " [?] ")
                created = time.strftime(
                    "%H:%M:%S", time.localtime(t["created_at"])
                ) if t["created_at"] else "?"
                lines.append(
                    f"  {status_icon} {t['id']} [{t['status']}]"
                    f" {t['command']}"
                    f" ({created})"
                )
            return "\n".join(lines)

    class GetTaskStatusTool(BaseTool):
        """查询任务状态"""
        name = "get_task_status"
        description = "获取后台任务的详细状态和输出"
        parameters = {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "任务 ID（submit_task 返回的 ID）",
                },
            },
            "required": ["task_id"],
        }

        async def execute(self, task_id: str) -> str:
            task = await queue.get_status(task_id)
            if not task:
                return f"未找到任务: {task_id}"

            created = time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(task["created_at"])
            ) if task["created_at"] else "?"
            completed = ""
            if task["completed_at"]:
                completed = time.strftime(
                    "%Y-%m-%d %H:%M:%S", time.localtime(task["completed_at"])
                )

            output = task.get("output", "")
            if len(output) > 5000:
                output = output[:2500] + "\n...（截断）...\n" + output[-2500:]

            lines = [
                f"任务: {task_id}",
                f"命令: {task['command']}",
                f"状态: {task['status']}",
                f"创建: {created}",
                f"完成: {completed or '进行中'}",
                "输出:",
                output if output else "（无输出）",
            ]
            return "\n".join(lines)

    class CancelTaskTool(BaseTool):
        """取消任务"""
        name = "cancel_task"
        description = "取消一个正在运行或等待中的后台任务"
        parameters = {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "要取消的任务 ID",
                },
            },
            "required": ["task_id"],
        }

        async def execute(self, task_id: str) -> str:
            if not task_id:
                return "错误: task_id 不能为空"
            task = await queue.get_status(task_id)
            if not task:
                return f"未找到任务: {task_id}"
            if task["status"] not in ("pending", "running"):
                return f"任务 {task_id} 无法取消（当前状态: {task['status']}）"
            cancelled = await queue.cancel(task_id)
            if cancelled:
                return f"任务 {task_id} 已取消。"
            return f"取消失败: {task_id}"

    return [
        SubmitTaskTool(),
        ListTasksTool(),
        GetTaskStatusTool(),
        CancelTaskTool(),
    ]
