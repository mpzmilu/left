"""
知识系统数据模型
===============
定义 Milvus 集合的 Schema 和 Python 数据类。
支持三种知识类型：
- tool_definition:  工具定义（name, schema, handler）
- skill_definition: SKILL.md 完整内容
- api_document:     API 接口文档

Milvus 集合名: agent_knowledge
"""

from dataclasses import dataclass, field
from typing import Any


# ----------------------------------------------------------------
# 知识条目类型
# ----------------------------------------------------------------

KNOWLEDGE_TYPES = {
    "tool_definition",   # 工具定义
    "skill_definition",  # Skill（SKILL.md）
    "api_document",      # API 文档
    "interaction_log",   # 成功的 Agent-用户交互记录
}


# ----------------------------------------------------------------
# Milvus 集合配置
# ----------------------------------------------------------------

MILVUS_COLLECTION_NAME = "agent_knowledge"
MILVUS_VECTOR_DIM = 768  # text-embedding-3-small 维度；回退用 384

# 集合字段定义
COLLECTION_FIELDS = [
    {"name": "id", "dtype": "VARCHAR", "max_length": 64, "is_primary": True},
    {"name": "type", "dtype": "VARCHAR", "max_length": 32},
    {"name": "name", "dtype": "VARCHAR", "max_length": 256},
    {"name": "summary", "dtype": "VARCHAR", "max_length": 1024},
    {"name": "content", "dtype": "VARCHAR", "max_length": 65535},
    {"name": "embedding", "dtype": "FLOAT_VECTOR", "dim": MILVUS_VECTOR_DIM},
    {"name": "metadata", "dtype": "JSON"},
]

# 索引配置
INDEX_CONFIG = {
    "index_type": "IVF_FLAT",
    "metric_type": "IP",  # 内积相似度
    "params": {"nlist": 128},
}


# ----------------------------------------------------------------
# Python 数据类
# ----------------------------------------------------------------

@dataclass
class KnowledgeEntry:
    """
    知识条目（Python 表示）

    对应 Milvus 集合中的一条记录。
    """
    id: str
    """唯一 ID（如 'tool_mysql_query' / 'skill_amap-geolocation'）"""
    type: str
    """知识类型（tool_definition / skill_definition / api_document）"""
    name: str
    """知识名称"""
    summary: str = ""
    """简短摘要（约 200 字，用于检索预览）"""
    content: str = ""
    """完整内容（工具代码 / SKILL.md / API 文档）"""
    embedding: list[float] = field(default_factory=list)
    """向量（768 维）"""
    metadata: dict[str, Any] = field(default_factory=dict)
    """额外元数据（版本、作者、标签等）"""

    @property
    def to_milvus(self) -> dict:
        """转换为 Milvus 插入格式"""
        return {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "summary": self.summary,
            "content": self.content,
            "embedding": self.embedding,
            "metadata": self.metadata,
        }

    @classmethod
    def from_milvus(cls, data: dict) -> "KnowledgeEntry":
        """从 Milvus 查询结果创建"""
        return cls(
            id=data.get("id", ""),
            type=data.get("type", ""),
            name=data.get("name", ""),
            summary=data.get("summary", ""),
            content=data.get("content", ""),
            embedding=data.get("embedding", []),
            metadata=data.get("metadata", {}),
        )


@dataclass
class SearchResult:
    """
    检索结果

    包含命中的知识条目和相似度分数。
    """
    entry: KnowledgeEntry
    score: float
    """相似度分数（0~1，越高越相似）"""


# ----------------------------------------------------------------
# 检索配置
# ----------------------------------------------------------------

# 检索时的相似度阈值
SEARCH_THRESHOLD_DIRECT = 0.85
"""直接命中阈值：高于此值直接加载使用"""

SEARCH_THRESHOLD_SIMILAR = 0.65
"""相似参考阈值：高于此值作为参考信息提供给用户/Agent"""

SEARCH_DEFAULT_TOP_K = 5
"""每次检索返回的最大结果数"""
