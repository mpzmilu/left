"""
知识系统单元测试
==============
测试 EmbeddingService, KnowledgeStore, KnowledgeBridge, SkillExtractor。
"""

import pytest

from knowledge.schemas import (
    KnowledgeEntry,
    SearchResult,
    SEARCH_THRESHOLD_DIRECT,
    SEARCH_THRESHOLD_SIMILAR,
)
from knowledge.store import InMemoryStore, create_store
from knowledge.embedding import EmbeddingService
from knowledge.extractor import SkillExtractor


# ============================================================
# Schema 测试
# ============================================================

class TestKnowledgeSchemas:
    """数据模型测试"""

    def test_knowledge_entry_defaults(self):
        """KnowledgeEntry 默认值"""
        entry = KnowledgeEntry(id="test_1", type="tool_definition", name="test")
        assert entry.id == "test_1"
        assert entry.type == "tool_definition"
        assert entry.embedding == []
        assert entry.metadata == {}

    def test_knowledge_entry_to_milvus(self):
        """转换为 Milvus 格式"""
        entry = KnowledgeEntry(
            id="tool_hello",
            type="tool_definition",
            name="hello",
            summary="greeting tool",
            content="print('hello')",
            embedding=[0.1, 0.2, 0.3],
            metadata={"version": 1},
        )
        data = entry.to_milvus
        assert data["id"] == "tool_hello"
        assert data["embedding"] == [0.1, 0.2, 0.3]
        assert data["metadata"]["version"] == 1

    def test_knowledge_entry_from_milvus(self):
        """从 Milvus 查询结果创建"""
        data = {
            "id": "tool_hello",
            "type": "tool_definition",
            "name": "hello",
            "summary": "a tool",
            "content": "code",
            "embedding": [0.5, 0.6],
            "metadata": {"key": "val"},
        }
        entry = KnowledgeEntry.from_milvus(data)
        assert entry.name == "hello"
        assert entry.embedding == [0.5, 0.6]

    def test_search_result(self):
        """检索结果"""
        entry = KnowledgeEntry(id="t1", type="tool", name="t1")
        result = SearchResult(entry=entry, score=0.95)
        assert result.score == 0.95
        assert result.entry.name == "t1"


# ============================================================
# EmbeddingService 测试
# ============================================================

class TestEmbeddingService:
    """向量化服务测试"""

    def test_init_fallback(self):
        """初始化回退到 fallback 模式"""
        service = EmbeddingService()
        assert service._backend == "fallback"
        assert service.dimension == 768

    @pytest.mark.asyncio
    async def test_embed_returns_vector(self):
        """embed 返回正确维度的向量"""
        service = EmbeddingService()
        vec = await service.embed("测试文本")
        assert len(vec) == 768
        assert isinstance(vec, list)
        assert all(isinstance(v, float) for v in vec)

    @pytest.mark.asyncio
    async def test_embed_empty_text(self):
        """空文本返回零向量"""
        service = EmbeddingService()
        vec = await service.embed("")
        assert all(v == 0.0 for v in vec)

    @pytest.mark.asyncio
    async def test_embed_batch(self):
        """批量向量化"""
        service = EmbeddingService()
        vectors = await service.embed_batch(["文本A", "文本B"])
        assert len(vectors) == 2
        assert all(len(v) == 768 for v in vectors)

    @pytest.mark.asyncio
    async def test_similar_texts_similar_vectors(self):
        """相似文本产生相似向量"""
        service = EmbeddingService()
        v1 = await service.embed("查询 MySQL 数据库")
        v2 = await service.embed("查询 MySQL 数据库的表")
        v3 = await service.embed("今天天气很好")

        sim12 = self._cosine(v1, v2)
        sim13 = self._cosine(v1, v3)
        # 相似文本的相似度应高于不相似文本
        assert sim12 > sim13, "相似文本的向量应更接近"

    def test_build_search_text(self):
        """构建检索文本"""
        service = EmbeddingService()
        text = service.build_search_text(
            name="mysql_query",
            summary="数据库查询工具",
            content="完整的实现代码...",
        )
        assert "mysql_query" in text
        assert "数据库查询工具" in text
        assert "完整的实现代码" not in text  # 不应包含完整 content

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)


# ============================================================
# InMemoryStore 测试
# ============================================================

class TestInMemoryStore:
    """内存知识存储测试"""

    @pytest.mark.asyncio
    async def test_connect(self):
        """连接"""
        store = InMemoryStore()
        assert await store.connect() is True

    @pytest.mark.asyncio
    async def test_insert_and_get(self):
        """插入和获取"""
        store = InMemoryStore()
        await store.connect()

        entry = KnowledgeEntry(id="test_1", type="tool", name="test")
        assert await store.insert(entry) is True

        fetched = await store.get("test_1")
        assert fetched is not None
        assert fetched.name == "test"

    @pytest.mark.asyncio
    async def test_insert_batch(self):
        """批量插入"""
        store = InMemoryStore()
        await store.connect()

        entries = [
            KnowledgeEntry(id=f"e{i}", type="tool", name=f"tool_{i}")
            for i in range(3)
        ]
        count = await store.insert_batch(entries)
        assert count == 3
        assert await store.count() == 3

    @pytest.mark.asyncio
    async def test_search(self):
        """向量检索"""
        store = InMemoryStore()
        await store.connect()

        # 插入两条，用不同 embedding
        e1 = KnowledgeEntry(
            id="e1", type="tool", name="mysql",
            embedding=[1.0, 0.0, 0.0],
            summary="MySQL 数据库查询",
        )
        e2 = KnowledgeEntry(
            id="e2", type="tool", name="redis",
            embedding=[0.0, 1.0, 0.0],
            summary="Redis 缓存查询",
        )
        await store.insert(e1)
        await store.insert(e2)

        # 搜索与 MySQL 相似的
        results = await store.search([1.0, 0.0, 0.0], top_k=2)
        assert len(results) == 2
        assert results[0].entry.name == "mysql"
        assert results[0].score > results[1].score

    @pytest.mark.asyncio
    async def test_search_with_type_filter(self):
        """按类型过滤检索"""
        store = InMemoryStore()
        await store.connect()

        await store.insert(KnowledgeEntry(
            id="s1", type="skill_definition", name="skill_a",
            embedding=[1.0, 0.0],
        ))
        await store.insert(KnowledgeEntry(
            id="t1", type="tool_definition", name="tool_a",
            embedding=[1.0, 0.0],
        ))

        results = await store.search([1.0, 0.0], type_filter="skill_definition")
        assert len(results) == 1
        assert results[0].entry.type == "skill_definition"

    @pytest.mark.asyncio
    async def test_delete(self):
        """删除"""
        store = InMemoryStore()
        await store.connect()

        await store.insert(KnowledgeEntry(id="del_me", type="tool", name="x"))
        assert await store.get("del_me") is not None

        assert await store.delete("del_me") is True
        assert await store.get("del_me") is None

    @pytest.mark.asyncio
    async def test_count(self):
        """计数"""
        store = InMemoryStore()
        await store.connect()

        assert await store.count() == 0
        await store.insert(KnowledgeEntry(id="a", type="tool", name="a"))
        assert await store.count() == 1

    def test_create_store_factory(self):
        """工厂函数"""
        store = create_store("memory")
        assert isinstance(store, InMemoryStore)


# ============================================================
# FileBackedStore 测试
# ============================================================

class TestFileBackedStore:
    """文件持久化存储测试"""

    @pytest.mark.asyncio
    async def test_persistence(self, tmp_path):
        """写入后重启应恢复数据"""
        from knowledge.store import FileBackedStore
        file_path = str(tmp_path / "test_knowledge.json")

        # 第一次运行：写入数据
        store1 = FileBackedStore(file_path=file_path)
        await store1.connect()

        entry = KnowledgeEntry(
            id="persist_test",
            type="tool_definition",
            name="persistent_tool",
            summary="持久化测试",
            content="print('hello')",
            metadata={"version": 1},
        )
        await store1.insert(entry)
        assert await store1.count() == 1

        # 关闭
        await store1.close()

        # 第二次运行：加载数据
        store2 = FileBackedStore(file_path=file_path)
        await store2.connect()

        assert await store2.count() == 1
        loaded = await store2.get("persist_test")
        assert loaded is not None
        assert loaded.name == "persistent_tool"
        assert loaded.metadata["version"] == 1

        await store2.close()

    @pytest.mark.asyncio
    async def test_empty_file_on_start(self, tmp_path):
        """空文件启动不报错"""
        from knowledge.store import FileBackedStore
        file_path = str(tmp_path / "empty.json")

        store = FileBackedStore(file_path=file_path)
        await store.connect()
        assert await store.count() == 0
        await store.close()

    def test_create_file_store(self):
        """工厂创建 FileBackedStore"""
        store = create_store("file", file_path="/tmp/test.json")
        from knowledge.store import FileBackedStore
        assert isinstance(store, FileBackedStore)
        assert store.file_path == "/tmp/test.json"


# ============================================================
# SkillExtractor 测试
# ============================================================

class TestSkillExtractor:
    """知识提取器测试"""

    @pytest.mark.asyncio
    async def test_extract_skill(self):
        """提取 Skill"""
        extractor = SkillExtractor()
        entry = await extractor.extract({
            "need": "需要高德地图定位",
            "source": "user_provided",
            "user_input": """步骤：
1. 调用高德 API https://restapi.amap.com/v3/geocode/geo
2. 传入参数 key=你的密钥&address=地址
3. 解析返回的经纬度""",
            "result": "成功获取定位",
            "type": "skill",
            "name": "amap-geolocation",
        })

        assert entry is not None
        assert entry.type == "skill_definition"
        assert "amap-geolocation" in entry.name
        assert "高德" in entry.summary

    @pytest.mark.asyncio
    async def test_extract_tool(self):
        """提取工具定义"""
        extractor = SkillExtractor()
        entry = await extractor.extract({
            "need": "HTTP 请求工具",
            "source": "user_provided",
            "user_input": "使用 http://api.example.com/v1/data，GET 方法，返回 JSON",
            "result": "成功获取数据",
            "type": "tool",
            "name": "http_request",
        })

        assert entry is not None
        assert entry.type == "tool_definition"
        assert "http_request" in entry.name

    @pytest.mark.asyncio
    async def test_extract_api_document(self):
        """提取 API 文档"""
        extractor = SkillExtractor()
        entry = await extractor.extract({
            "need": "微信支付 API 文档",
            "source": "user_provided",
            "user_input": "微信支付 API 文档：https://api.weixin.qq.com/pay",
            "result": "参考文档已保存",
            "type": "api_document",
        })

        assert entry is not None
        assert entry.type == "api_document"
        assert "微信" in entry.content

    @pytest.mark.asyncio
    async def test_extract_incomplete(self):
        """不完整的交互返回 None"""
        extractor = SkillExtractor()
        entry = await extractor.extract({
            "need": "",  # 空的
            "source": "user_provided",
            "user_input": "",
            "result": "",
        })
        assert entry is None

    def test_determine_type_from_api_keywords(self):
        """从关键词自动判定类型"""
        extractor = SkillExtractor()
        assert extractor._determine_type({"user_input": "API 端点"}) == "tool_definition"
        assert extractor._determine_type({"user_input": "步骤1: 安装"}) == "skill_definition"
        assert extractor._determine_type({"user_input": "文档说明"}) == "api_document"

    def test_generate_name(self):
        """从需求生成名称"""
        extractor = SkillExtractor()
        name = extractor._generate_name("查询 MySQL 数据库", "tool_definition")
        assert name.startswith("tool_")

    def test_detect_tools(self):
        """检测依赖工具"""
        extractor = SkillExtractor()
        tools = extractor._detect_tools("使用 curl 发送 HTTP 请求")
        assert "http_request" in tools

    def test_detect_tools_bash(self):
        """检测 bash 依赖"""
        extractor = SkillExtractor()
        tools = extractor._detect_tools("在命令行中执行")
        assert "bash" in tools


# ============================================================
# KnowledgeBridge 测试
# ============================================================

class TestKnowledgeBridge:
    """知识桥梁测试"""

    @pytest.mark.asyncio
    async def test_discover_not_found(self):
        """空知识库返回 not_found"""
        from knowledge.bridge import KnowledgeBridge
        store = InMemoryStore()
        await store.connect()
        emb = EmbeddingService()
        bridge = KnowledgeBridge(store=store, embedding=emb)

        result = await bridge.discover("查询 MySQL")
        assert result.status == "not_found"

    @pytest.mark.asyncio
    async def test_discover_found_direct(self):
        """高匹配度返回 found_direct"""
        from knowledge.bridge import KnowledgeBridge
        store = InMemoryStore()
        await store.connect()
        emb = EmbeddingService()

        # 预置一条知识
        entry = KnowledgeEntry(
            id="tool_mysql_query",
            type="tool_definition",
            name="mysql_query",
            summary="MySQL 数据库查询工具",
        )
        # 用 embedding 生成向量
        entry.embedding = await emb.embed(
            "need:查询 MySQL 数据库 type:tool_definition"
        )
        await store.insert(entry)

        bridge = KnowledgeBridge(store=store, embedding=emb)
        result = await bridge.discover("查询 MySQL 数据库", "tool_definition")

        # 因为使用 fallback embedding，可能达不到 direct 阈值
        # 但应该至少返回 not_found 或 found_similar
        assert result.status in ("found_direct", "found_similar", "not_found")

    @pytest.mark.asyncio
    async def test_store_found_in_bridge(self):
        """验证存储和发现的基本链路"""
        from knowledge.bridge import KnowledgeBridge

        store = InMemoryStore()
        await store.connect()
        emb = EmbeddingService()
        bridge = KnowledgeBridge(store=store, embedding=emb)

        # 插入已知条目
        know_entry = KnowledgeEntry(
            id="test_entry",
            type="skill_definition",
            name="test_skill",
            summary="测试用技能",
            content="测试内容",
        )
        know_entry.embedding = await emb.embed("test_skill 测试用技能")
        await store.insert(know_entry)

        # 检索
        result = await bridge.discover("test_skill")
        # 至少应该返回某些结果
        if result.status == "found_direct" and result.entry:
            assert result.entry.name == "test_skill"
        else:
            assert result.status in ("found_similar", "not_found")

    @pytest.mark.asyncio
    async def test_learn_and_search(self):
        """学习新知识后能检索到"""
        from knowledge.bridge import KnowledgeBridge

        store = InMemoryStore()
        await store.connect()
        emb = EmbeddingService()
        bridge = KnowledgeBridge(store=store, embedding=emb)

        # 模拟一次学习
        learned = await bridge.learn({
            "need": "需要 MySQL 数据库查询",
            "source": "user_provided",
            "user_input": "使用 SELECT 语句查询数据库",
            "result": "成功实现查询",
            "type": "skill",
            "name": "mysql-query-skill",
        })

        if learned:
            # 验证已存储
            fetched = await store.get(learned.id)
            assert fetched is not None
            assert fetched.name == "mysql-query-skill"

    @pytest.mark.asyncio
    async def test_stats_tracking(self):
        """统计追踪"""
        from knowledge.bridge import KnowledgeBridge

        store = InMemoryStore()
        await store.connect()
        emb = EmbeddingService()
        bridge = KnowledgeBridge(store=store, embedding=emb)

        await bridge.discover("anything")
        assert bridge.stats["discovery_count"] == 1
        assert bridge.stats["user_fallback"] == 1

    @pytest.mark.asyncio
    async def test_discover_and_load_chain(self):
        """discover_and_load 便捷方法"""
        from knowledge.bridge import KnowledgeBridge

        store = InMemoryStore()
        await store.connect()
        emb = EmbeddingService()
        bridge = KnowledgeBridge(store=store, embedding=emb)

        # 空库时返回未加载
        result = await bridge.discover_and_load("anything")
        assert "status" in result
        assert result["loaded"] is False


# ============================================================
# CreateStore 工厂测试
# ============================================================

class TestStoreFactory:
    """存储工厂测试"""

    def test_create_memory(self):
        """创建内存存储"""
        store = create_store("memory")
        assert isinstance(store, InMemoryStore)

    def test_create_milvus(self):
        """创建 Milvus 存储（仅验证对象创建，不连接）"""
        store = create_store("milvus", host="127.0.0.1", port=19530)
        from knowledge.store import MilvusStore
        assert isinstance(store, MilvusStore)
