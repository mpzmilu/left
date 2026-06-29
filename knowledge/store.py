"""
知识存储
=======
封装 Milvus 的 CRUD 和搜索操作。
提供 InMemoryStore 作为开发和回退方案。

使用方式：
    # 生产环境
    store = MilvusStore(host="localhost", port=19530)
    await store.connect()

    # 开发测试
    store = InMemoryStore()
"""

import asyncio
import json
import logging
import uuid
from typing import Any

from knowledge.schemas import (
    KnowledgeEntry,
    SearchResult,
    SEARCH_THRESHOLD_DIRECT,
    SEARCH_THRESHOLD_SIMILAR,
    SEARCH_DEFAULT_TOP_K,
    MILVUS_COLLECTION_NAME,
    COLLECTION_FIELDS,
    INDEX_CONFIG,
)

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# KnowledgeStore (抽象基类)
# ----------------------------------------------------------------

class KnowledgeStore:
    """
    知识存储抽象接口

    定义了 insert/search/delete 等核心操作。
    子类：MilvusStore（生产）、InMemoryStore（测试）
    """

    async def connect(self) -> bool:
        """连接存储后端"""
        raise NotImplementedError

    async def close(self) -> None:
        """关闭连接"""
        raise NotImplementedError

    async def insert(self, entry: KnowledgeEntry) -> bool:
        """插入一条知识"""
        raise NotImplementedError

    async def insert_batch(self, entries: list[KnowledgeEntry]) -> int:
        """批量插入"""
        raise NotImplementedError

    async def search(
        self,
        vector: list[float],
        top_k: int = SEARCH_DEFAULT_TOP_K,
        type_filter: str | None = None,
    ) -> list[SearchResult]:
        """向量检索"""
        raise NotImplementedError

    async def get(self, id: str) -> KnowledgeEntry | None:
        """按 ID 获取"""
        raise NotImplementedError

    async def delete(self, id: str) -> bool:
        """删除"""
        raise NotImplementedError

    async def count(self) -> int:
        """统计条目数"""
        raise NotImplementedError


# ----------------------------------------------------------------
# InMemoryStore（开发/测试用）
# ----------------------------------------------------------------

class InMemoryStore(KnowledgeStore):
    """
    内存知识存储（开发/测试用）

    用 Python dict + asyncio.Lock 模拟 Milvus。
    """

    def __init__(self):
        self._entries: dict[str, KnowledgeEntry] = {}
        self._lock = asyncio.Lock()
        self._connected = False

    async def connect(self) -> bool:
        self._connected = True
        logger.info("InMemoryStore 已就绪")
        return True

    async def close(self) -> None:
        self._connected = False
        self._entries.clear()

    async def insert(self, entry: KnowledgeEntry) -> bool:
        if not entry.id:
            entry.id = f"entry_{uuid.uuid4().hex[:8]}"
        async with self._lock:
            self._entries[entry.id] = entry
        logger.debug("InMemoryStore 插入: %s (%s)", entry.id, entry.name)
        return True

    async def insert_batch(self, entries: list[KnowledgeEntry]) -> int:
        count = 0
        for entry in entries:
            if await self.insert(entry):
                count += 1
        return count

    async def search(
        self,
        vector: list[float],
        top_k: int = SEARCH_DEFAULT_TOP_K,
        type_filter: str | None = None,
    ) -> list[SearchResult]:
        if not self._entries:
            return []

        results: list[SearchResult] = []
        async with self._lock:
            for entry in self._entries.values():
                if type_filter and entry.type != type_filter:
                    continue
                score = self._cosine_similarity(vector, entry.embedding)
                results.append(SearchResult(entry=entry, score=score))

        # 按分数降序排列
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    async def get(self, id: str) -> KnowledgeEntry | None:
        async with self._lock:
            return self._entries.get(id)

    async def delete(self, id: str) -> bool:
        async with self._lock:
            if id in self._entries:
                del self._entries[id]
                return True
            return False

    async def count(self) -> int:
        async with self._lock:
            return len(self._entries)

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """余弦相似度"""
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)


# ----------------------------------------------------------------
# FileBackedStore（个人部署用，重启不丢知识）
# ----------------------------------------------------------------

class FileBackedStore(InMemoryStore):
    """
    文件持久化的内存知识存储

    在 InMemoryStore 基础上增加 JSON 文件持久化。
    每次 insert/delete 自动保存到文件，重启时自动加载。

    足够个人/小团队使用，不需要跑 Milvus。
    """

    def __init__(self, file_path: str = "knowledge_store.json"):
        """
        初始化

        Args:
            file_path: 持久化文件路径
        """
        super().__init__()
        self.file_path = file_path
        self._dirty = False
        self._save_task: asyncio.Task | None = None
        self._debounce_seconds = 2.0  # 防抖窗口

    async def connect(self) -> bool:
        """连接（从文件加载已有数据）"""
        self._connected = True
        loaded = await self._load_from_file()
        logger.info(
            "FileBackedStore 已就绪: %s (%d 条目)",
            self.file_path, loaded,
        )
        return True

    async def close(self) -> None:
        """关闭（取消防抖，立即保存数据到文件）"""
        if self._save_task and not self._save_task.done():
            self._save_task.cancel()
            try:
                await self._save_task
            except (asyncio.CancelledError, Exception):
                pass
        await self._save_to_file()
        self._connected = False
        self._entries.clear()
        logger.info("FileBackedStore 已关闭，数据已保存")

    async def insert(self, entry: KnowledgeEntry) -> bool:
        """插入并持久化（防抖写入）"""
        result = await super().insert(entry)
        if result:
            self._dirty = True
            self._debounced_save()
        return result

    async def insert_batch(self, entries: list[KnowledgeEntry]) -> int:
        """批量插入并持久化（防抖写入）"""
        count = await super().insert_batch(entries)
        if count > 0:
            self._dirty = True
            self._debounced_save()
        return count

    async def delete(self, id: str) -> bool:
        """删除并持久化（防抖写入）"""
        result = await super().delete(id)
        if result:
            self._dirty = True
            self._debounced_save()
        return result

    def _debounced_save(self) -> None:
        """防抖保存：取消上次待处理的保存任务，延迟后写入"""
        if self._save_task and not self._save_task.done():
            self._save_task.cancel()
        self._save_task = asyncio.create_task(self._delayed_save())

    async def _delayed_save(self) -> None:
        """延迟写入（防抖）"""
        try:
            await asyncio.sleep(self._debounce_seconds)
        except asyncio.CancelledError:
            return  # 防抖期间有新写入，取消本次保存
        await self._save_to_file()

    async def _save_to_file(self) -> None:
        """将数据序列化到文件（原子写入 + 异步 I/O）"""
        if not self._dirty:
            return
        try:
            import json as json_module
            data = []
            async with self._lock:
                for entry in self._entries.values():
                    data.append({
                        "id": entry.id,
                        "type": entry.type,
                        "name": entry.name,
                        "summary": entry.summary,
                        "content": entry.content,
                        "embedding": entry.embedding,
                        "metadata": entry.metadata,
                    })

            # 在 async_to_thread 中同步写文件，不阻塞事件循环
            await asyncio.to_thread(self._sync_save, data)
            self._dirty = False
        except Exception as e:
            logger.error("知识存储持久化失败: %s", e)

    def _sync_save(self, data: list[dict]) -> None:
        """同步写文件（在 asyncio.to_thread 中执行）"""
        import os
        import json as json_module
        tmp_path = self.file_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json_module.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.file_path)  # 原子替换

    async def _load_from_file(self) -> int:
        """从文件加载数据"""
        try:
            import json as json_module
            import os
            # 如果 .tmp 存在且比正式文件新（上次写入崩溃），优先恢复
            tmp_path = self.file_path + ".tmp"
            load_path = self.file_path
            if os.path.exists(tmp_path):
                if not os.path.exists(load_path) or os.path.getmtime(tmp_path) > os.path.getmtime(load_path):
                    logger.warning("检测到上次写入可能中断，从 .tmp 恢复数据")
                    load_path = tmp_path
            if not os.path.exists(load_path):
                return 0
            with open(load_path, "r", encoding="utf-8") as f:
                data = json_module.load(f)
            count = 0
            async with self._lock:
                for item in data:
                    entry = KnowledgeEntry(
                        id=item.get("id", ""),
                        type=item.get("type", ""),
                        name=item.get("name", ""),
                        summary=item.get("summary", ""),
                        content=item.get("content", ""),
                        embedding=item.get("embedding", []),
                        metadata=item.get("metadata", {}),
                    )
                    self._entries[entry.id] = entry
                    count += 1
            return count
        except Exception as e:
            logger.error("知识存储加载失败: %s", e)
            return 0


# ----------------------------------------------------------------
# MilvusStore（生产用）
# ----------------------------------------------------------------

class MilvusStore(KnowledgeStore):
    """
    Milvus 知识存储（生产用）

    使用 pymilvus 连接到 Milvus 服务。
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 19530,
        collection_name: str = MILVUS_COLLECTION_NAME,
    ):
        """
        初始化 Milvus 存储

        Args:
            host: Milvus 主机
            port: Milvus 端口
            collection_name: 集合名
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self._collection: Any = None
        self._connected = False

    async def connect(self) -> bool:
        """连接 Milvus 并确保集合存在"""
        try:
            from pymilvus import (
                connections,
                Collection,
                CollectionSchema,
                FieldSchema,
                DataType,
                utility,
            )

            # 连接
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port,
            )

            # 检查集合是否存在
            if utility.has_collection(self.collection_name):
                self._collection = Collection(self.collection_name)
                logger.info("Milvus 集合已存在: %s", self.collection_name)
            else:
                # 创建集合
                fields = []
                for fdef in COLLECTION_FIELDS:
                    dtype = getattr(DataType, fdef["dtype"])
                    if fdef["name"] == "id":
                        fields.append(FieldSchema(
                            name="id", dtype=dtype, is_primary=True,
                            max_length=fdef.get("max_length", 64),
                        ))
                    elif fdef["dtype"] == "FLOAT_VECTOR":
                        fields.append(FieldSchema(
                            name="embedding", dtype=dtype,
                            dim=fdef.get("dim", 768),
                        ))
                    elif fdef["dtype"] == "JSON":
                        fields.append(FieldSchema(
                            name="metadata", dtype=dtype,
                        ))
                    else:
                        fields.append(FieldSchema(
                            name=fdef["name"], dtype=dtype,
                            max_length=fdef.get("max_length", 256),
                        ))

                schema = CollectionSchema(fields=fields, description="Agent 知识库")
                self._collection = Collection(
                    name=self.collection_name,
                    schema=schema,
                )

                # 创建索引
                self._collection.create_index(
                    field_name="embedding",
                    index_params=INDEX_CONFIG,
                )
                logger.info("Milvus 集合已创建: %s", self.collection_name)

            self._collection.load()
            self._connected = True
            logger.info("Milvus 连接成功: %s:%d", self.host, self.port)
            return True

        except ImportError:
            logger.error("pymilvus 未安装，请执行 pip install pymilvus")
            return False
        except Exception as e:
            logger.error("Milvus 连接失败: %s", e)
            return False

    async def close(self) -> None:
        if self._connected:
            try:
                from pymilvus import connections
                connections.disconnect("default")
            except Exception:
                pass
            self._connected = False

    async def insert(self, entry: KnowledgeEntry) -> bool:
        if not self._connected or self._collection is None:
            logger.warning("Milvus 未连接")
            return False
        try:
            data = entry.to_milvus
            # metadata 需要转为 JSON 字符串（Milvus JSON 字段）
            if isinstance(data.get("metadata"), dict):
                data["metadata"] = json.dumps(data["metadata"], ensure_ascii=False)
            self._collection.insert([data])
            self._collection.flush()
            return True
        except Exception as e:
            logger.error("Milvus 插入失败: %s", e)
            return False

    async def insert_batch(self, entries: list[KnowledgeEntry]) -> int:
        """批量插入（使用 Milvus 批量 API，一次网络往返）"""
        if not self._connected or self._collection is None:
            logger.warning("Milvus 未连接")
            return 0

        try:
            data_list = []
            for entry in entries:
                data = entry.to_milvus
                if isinstance(data.get("metadata"), dict):
                    data["metadata"] = json.dumps(data["metadata"], ensure_ascii=False)
                data_list.append(data)

            self._collection.insert(data_list)
            self._collection.flush()
            logger.debug("Milvus 批量插入 %d 条", len(data_list))
            return len(data_list)
        except Exception as e:
            logger.error("Milvus 批量插入失败: %s", e)
            return 0

    async def search(
        self,
        vector: list[float],
        top_k: int = SEARCH_DEFAULT_TOP_K,
        type_filter: str | None = None,
    ) -> list[SearchResult]:
        if not self._connected or self._collection is None:
            logger.warning("Milvus 未连接")
            return []

        try:
            self._collection.load()

            search_params = {
                "metric_type": INDEX_CONFIG["metric_type"],
                "params": {"nprobe": 16},
            }

            expr = None
            if type_filter:
                expr = f'type == "{type_filter}"'

            results = self._collection.search(
                data=[vector],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=expr,
                output_fields=["id", "type", "name", "summary", "content", "metadata"],
            )

            search_results: list[SearchResult] = []
            if results:
                for hit in results[0]:
                    entry = KnowledgeEntry(
                        id=hit.entity.get("id"),
                        type=hit.entity.get("type"),
                        name=hit.entity.get("name"),
                        summary=hit.entity.get("summary", ""),
                        content=hit.entity.get("content", ""),
                        embedding=vector,
                        metadata={},
                    )
                    search_results.append(SearchResult(
                        entry=entry,
                        score=hit.score,
                    ))

            return search_results

        except Exception as e:
            logger.error("Milvus 检索失败: %s", e)
            return []

    async def get(self, id: str) -> KnowledgeEntry | None:
        if not self._connected or self._collection is None:
            return None
        try:
            results = self._collection.query(
                expr=f'id == "{id}"',
                output_fields=["id", "type", "name", "summary", "content", "metadata"],
            )
            if results:
                return KnowledgeEntry.from_milvus(results[0])
            return None
        except Exception as e:
            logger.error("Milvus 查询失败: %s", e)
            return None

    async def delete(self, id: str) -> bool:
        if not self._connected or self._collection is None:
            return False
        try:
            self._collection.delete(f'id == "{id}"')
            return True
        except Exception as e:
            logger.error("Milvus 删除失败: %s", e)
            return False

    async def count(self) -> int:
        if not self._connected or self._collection is None:
            return 0
        try:
            self._collection.load()
            return self._collection.num_entities
        except Exception:
            return 0


# ----------------------------------------------------------------
# 工厂函数
# ----------------------------------------------------------------

def create_store(mode: str = "memory", **kwargs) -> KnowledgeStore:
    """
    创建知识存储实例

    Args:
        mode: "memory"（开发/测试）或 "milvus"（生产）
        **kwargs: 传递给具体实现的参数

    Returns:
        KnowledgeStore: 存储实例
    """
    if mode == "milvus":
        return MilvusStore(
            host=kwargs.get("host", "localhost"),
            port=kwargs.get("port", 19530),
        )
    if mode == "file":
        return FileBackedStore(
            file_path=kwargs.get("file_path", "knowledge_store.json"),
        )
    return InMemoryStore()
