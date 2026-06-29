"""
会话历史持久化
=============
保存和加载会话历史，支持 --resume 和 --list-sessions。

JSONL 格式：每行一个 JSON 对象 {role, content, timestamp}。
原子写入模式（.tmp + os.replace）防止崩溃导致数据损坏。
自动清理旧会话，保留最新 N 个。
"""

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from tools.base import BaseTool

logger = logging.getLogger(__name__)


MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "50"))


class SessionStore:
    """
    会话历史存储。

    每条消息一行 JSONL，写入采用原子模式：
    1. 追加写入 .tmp 文件
    2. os.replace 替换正式文件
    3. 启动时自动恢复崩溃前的 .tmp
    """

    def __init__(self, session_dir: str = ".sessions"):
        self.session_dir = Path(session_dir)
        self._current_session_id: str | None = None
        self._current_path: Path | None = None
        self._lock = asyncio.Lock()
        self._entries: list[dict[str, Any]] = []

    def create_session(self) -> str:
        """创建新会话，返回 session_id"""
        self.session_dir.mkdir(parents=True, exist_ok=True)
        session_id = f"session_{uuid.uuid4().hex[:12]}"
        self._current_session_id = session_id
        self._current_path = self.session_dir / f"{session_id}.jsonl"
        self._entries = []
        # 创建时自动清理旧会话
        self._auto_clean()
        logger.info("创建新会话: %s", session_id)
        return session_id

    def load_session(self, session_id: str) -> list[dict[str, Any]]:
        """加载指定会话的消息历史"""
        path = self.session_dir / f"{session_id}.jsonl"
        if not path.exists():
            logger.warning("会话文件不存在: %s", path)
            return []
        # 检查 .tmp 恢复
        tmp_path = self.session_dir / f"{session_id}.jsonl.tmp"
        load_path = path
        if tmp_path.exists():
            if not path.exists() or tmp_path.stat().st_mtime > path.stat().st_mtime:
                logger.warning("检测到上次写入可能中断，从 .tmp 恢复: %s", session_id)
                load_path = tmp_path

        self._current_session_id = session_id
        self._current_path = path
        self._entries = []
        try:
            with open(load_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entry = json.loads(line)
                        self._entries.append(entry)
            logger.info("已加载会话 %s (%d 条消息)", session_id, len(self._entries))
            return list(self._entries)
        except Exception as e:
            logger.error("加载会话失败: %s", e)
            return []

    async def append(self, role: str, content: str) -> None:
        """追加一条消息到当前会话"""
        if not self._current_path:
            self.create_session()
        entry = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
        }
        async with self._lock:
            self._entries.append(entry)
            await self._flush_entry(entry)

    async def append_batch(self, messages: list[tuple[str, str]]) -> None:
        """批量追加消息"""
        for role, content in messages:
            await self.append(role, content)

    async def _flush_entry(self, entry: dict) -> None:
        """原子写入所有条目到 JSONL 文件（异步线程中执行）"""
        if not self._current_path:
            return
        entries_snapshot = list(self._entries)
        current_path = self._current_path
        await asyncio.to_thread(self._sync_flush, entries_snapshot, current_path)

    def _sync_flush(self, entries: list[dict], path: Path) -> None:
        """同步写 JSONL（在 asyncio.to_thread 中执行）"""
        tmp_path = path.with_suffix(".jsonl.tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                for e in entries:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            os.replace(tmp_path, path)
        except Exception as e:
            logger.error("写入会话历史失败: %s", e)

    def list_sessions(self) -> list[dict[str, Any]]:
        """列出所有会话"""
        if not self.session_dir.exists():
            return []
        sessions = []
        for path in sorted(self.session_dir.glob("session_*.jsonl"), reverse=True):
            if path.name.endswith(".tmp"):
                continue
            session_id = path.stem
            mtime = path.stat().st_mtime
            summary = ""
            try:
                with open(path, "r", encoding="utf-8") as f:
                    first = f.readline().strip()
                    if first:
                        entry = json.loads(first)
                        summary = entry.get("content", "")[:80]
            except Exception:
                pass
            sessions.append({
                "id": session_id,
                "time": time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)),
                "summary": summary,
                "size": path.stat().st_size,
            })

        self._auto_clean()
        return sessions

    def _auto_clean(self) -> None:
        """自动清理旧会话，保留最新 N 个"""
        files = sorted(self.session_dir.glob("session_*.jsonl"))
        if len(files) > MAX_SESSIONS:
            for f in files[:-MAX_SESSIONS]:
                try:
                    f.unlink()
                    # 也删对应的 .tmp
                    tmp = f.with_suffix(".jsonl.tmp")
                    if tmp.exists():
                        tmp.unlink()
                    logger.info("清理旧会话: %s", f.name)
                except OSError as e:
                    logger.warning("清理会话失败: %s", e)

    @property
    def current_session_id(self) -> str | None:
        return self._current_session_id

    @property
    def entries(self) -> list[dict[str, Any]]:
        """当前会话的所有消息"""
        return list(self._entries)

    def get_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """获取最近 N 条消息"""
        return self._entries[-limit:] if self._entries else []


# ----------------------------------------------------------------
# RecentSessionsTool — Agent 可查询自己的会话历史
# ----------------------------------------------------------------

class RecentSessionsTool(BaseTool):
    """查询最近的会话历史（Agent 自省用）"""

    name = "recent_sessions"
    description = "查询近期的会话历史记录，包括之前的任务对话"
    parameters = {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "最近 N 条消息（默认 10）",
            },
        },
    }

    def __init__(self, store: SessionStore | None = None):
        self._store = store

    async def execute(self, limit: int = 10) -> str:
        if not self._store or not self._store.entries:
            return "当前无会话历史。"
        recent = self._store.get_recent(max(limit, 1))
        if not recent:
            return "当前无会话历史。"
        lines = []
        for e in recent:
            ts = time.strftime("%H:%M:%S", time.localtime(e.get("timestamp", 0)))
            role = e.get("role", "?")
            content = str(e.get("content", ""))[:200]
            lines.append(f"[{ts}] {role}: {content}")
        return "\n".join(lines)
