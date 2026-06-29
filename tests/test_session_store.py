"""
会话历史持久化单元测试
====================
测试 SessionStore 的创建、加载、追加、列表、自动清理。
"""

import os
import time
import pytest

from tools.session_store import SessionStore


class TestSessionStore:
    """SessionStore 单元测试"""

    @pytest.mark.asyncio
    async def test_create_session(self, tmp_path):
        """创建新会话"""
        store = SessionStore(session_dir=str(tmp_path / "sessions"))
        session_id = store.create_session()
        assert session_id.startswith("session_")
        assert store.current_session_id == session_id

    @pytest.mark.asyncio
    async def test_append_and_recover(self, tmp_path):
        """追加消息后加载应恢复"""
        store = SessionStore(session_dir=str(tmp_path / "sessions"))
        store.create_session()

        await store.append("user", "你好")
        await store.append("assistant", "你好！有什么可以帮助你的？")

        assert len(store.entries) == 2

        # 重新加载应恢复数据
        session_id = store.current_session_id
        store2 = SessionStore(session_dir=str(tmp_path / "sessions"))
        messages = store2.load_session(session_id)
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "你好"

    @pytest.mark.asyncio
    async def test_list_sessions(self, tmp_path):
        """列出会话"""
        store = SessionStore(session_dir=str(tmp_path / "sessions"))
        store.create_session()
        await store.append("user", "任务1")
        await store.append("user", "任务2")

        sessions = store.list_sessions()
        assert len(sessions) >= 1
        assert sessions[0]["id"] == store.current_session_id

    @pytest.mark.asyncio
    async def test_load_nonexistent_session(self, tmp_path):
        """加载不存在的会话返回空列表"""
        store = SessionStore(session_dir=str(tmp_path / "sessions"))
        messages = store.load_session("session_nonexistent")
        assert messages == []

    @pytest.mark.asyncio
    async def test_append_without_create(self, tmp_path):
        """未创建会话时 append 会自动创建"""
        store = SessionStore(session_dir=str(tmp_path / "sessions"))
        assert store.current_session_id is None

        await store.append("user", "自动创建")
        assert store.current_session_id is not None
        assert len(store.entries) == 1

    @pytest.mark.asyncio
    async def test_get_recent(self, tmp_path):
        """获取最近消息"""
        store = SessionStore(session_dir=str(tmp_path / "sessions"))
        store.create_session()

        for i in range(5):
            await store.append("user", f"msg_{i}")

        recent = store.get_recent(limit=3)
        assert len(recent) == 3
        assert recent[-1]["content"] == "msg_4"

    @pytest.mark.asyncio
    async def test_atomic_write(self, tmp_path):
        """原子写入不损坏数据"""
        store = SessionStore(session_dir=str(tmp_path / "sessions"))
        store.create_session()

        await store.append("user", "原子测试")
        session_id = store.current_session_id

        # 模拟写入中断：.tmp 文件比正式文件更新
        path = store._current_path
        tmp_path_file = path.with_suffix(".jsonl.tmp")
        with open(tmp_path_file, "w", encoding="utf-8") as f:
            f.write('{"role": "user", "content": "恢复测试", "timestamp": 1}\n')
        # 让 .tmp 比正式文件更新
        os.utime(tmp_path_file, (time.time(), time.time() + 10))

        # 加载应优先用 .tmp
        store2 = SessionStore(session_dir=str(store.session_dir))
        messages = store2.load_session(session_id)
        assert len(messages) >= 1

    @pytest.mark.asyncio
    async def test_auto_clean(self, tmp_path, monkeypatch):
        """自动清理旧会话"""
        monkeypatch.setattr("tools.session_store.MAX_SESSIONS", 3)

        store = SessionStore(session_dir=str(tmp_path / "sessions"))

        # 创建 5 个会话
        for i in range(5):
            store.create_session()
            await store.append("user", f"session_{i}")
            time.sleep(0.01)  # 确保 mtime 不同

        # 清理后最多保留 3 个
        store._auto_clean()
        remaining = list(store.session_dir.glob("session_*.jsonl"))
        # 排除 .tmp 文件
        remaining = [f for f in remaining if not f.name.endswith(".tmp")]
        assert len(remaining) <= 3
