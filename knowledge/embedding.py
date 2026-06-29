"""
文本向量化服务
============
将文本转为向量，用于 Milvus 相似度检索。

支持三种模式（按优先级）：
1. OpenAI embedding API（text-embedding-3-small，768 维）
2. sentence-transformers 本地模型（384 维）
3. 关键词回退（基于字符二元组，仅用于开发和回退）

策略：对工具/Skill 的描述，使用 name + summary 生成检索向量。
对长文本，使用 summary 而非 content 以节省 token 和维度。
"""

import hashlib
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------
# EmbeddingService
# ----------------------------------------------------------------

class EmbeddingService:
    """
    向量化服务

    自动选择最佳可用后端：
    1. OpenAI API（需 OPENAI_API_KEY）
    2. sentence-transformers（需安装）
    3. 基于 hash 的简单向量（开发回退）
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "text-embedding-3-small",
        dimension: int = 768,
    ):
        """
        初始化

        Args:
            api_key: API 密钥（OpenAI 或兼容提供商）
            base_url: API 地址（如 https://api.openai.com/v1）
                     传入 DeepSeek 等非 OpenAI 地址时会自动跳过 embedding API）
            model: embedding 模型名
            dimension: 向量维度
        """
        self.model = model
        self.dimension = dimension
        self._backend: str | None = None
        self._openai_client: Any = None
        self._local_model: Any = None

        # 检测提供商：DeepSeek 等不支持 embedding API，直接跳过
        _skip_openai_embedding = False
        if base_url and ("deepseek" in base_url.lower() or "custom" in base_url.lower()):
            _skip_openai_embedding = True
            logger.info("提供商不支持 embedding API（%s），使用回退模式", base_url)

        # 尝试初始化 OpenAI 后端
        if api_key and not _skip_openai_embedding:
            try:
                from openai import AsyncOpenAI
                client_kwargs: dict[str, Any] = {"api_key": api_key}
                if base_url:
                    client_kwargs["base_url"] = base_url
                self._openai_client = AsyncOpenAI(**client_kwargs)
                self._backend = "openai"
                logger.info("Embedding 后端: OpenAI (%s, dim=%d)", model, dimension)
                return
            except Exception as e:
                logger.warning("OpenAI 客户端初始化失败: %s", e)

        # 尝试初始化本地模型
        try:
            import sentence_transformers
            self._local_model = sentence_transformers.SentenceTransformer(
                "all-MiniLM-L6-v2",
            )
            self.dimension = 384
            self._backend = "local"
            logger.info("Embedding 后端: sentence-transformers (dim=384)")
            return
        except ImportError:
            logger.info("sentence-transformers 未安装，使用回退模式")
        except Exception as e:
            logger.warning("本地模型加载失败: %s", e)

        # 回退
        self._backend = "fallback"
        logger.info("Embedding 后端: 回退模式（关键词 hash，dim=%d）", dimension)

    # ----------------------------------------------------------------
    # 向量化
    # ----------------------------------------------------------------

    async def embed(self, text: str) -> list[float]:
        """
        将单段文本转为向量

        Args:
            text: 输入文本

        Returns:
            list[float]: 向量
        """
        if not text or not text.strip():
            return self._zero_vector()

        if self._backend == "openai":
            return await self._embed_openai(text)
        elif self._backend == "local":
            return self._embed_local(text)
        else:
            return self._embed_fallback(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        批量向量化

        Args:
            texts: 文本列表

        Returns:
            list[list[float]]: 向量列表
        """
        if not texts:
            return []

        if self._backend == "openai":
            return await self._embed_openai_batch(texts)
        elif self._backend == "local":
            return [self._embed_local(t) for t in texts]
        else:
            return [self._embed_fallback(t) for t in texts]

    def build_search_text(
        self,
        name: str,
        summary: str = "",
        content: str = "",
    ) -> str:
        """
        构建用于检索的文本

        工具/Skill 的检索文本 = name + summary（不含完整 content）
        这确保检索聚焦在"这是什么"而非具体实现细节。

        Args:
            name: 名称
            summary: 摘要
            content: 完整内容（仅当 summary 为空时使用）

        Returns:
            str: 检索文本
        """
        text = name
        if summary:
            text += " " + summary
        elif content:
            text += " " + content[:500]
        return text

    # ----------------------------------------------------------------
    # 后端实现
    # ----------------------------------------------------------------

    async def _embed_openai(self, text: str) -> list[float]:
        """OpenAI Embedding API"""
        try:
            response = await self._openai_client.embeddings.create(
                model=self.model,
                input=text[:8000],
            )
            return response.data[0].embedding
        except Exception as e:
            logger.warning("OpenAI embedding 失败: %s", e)
            return self._embed_fallback(text)

    async def _embed_openai_batch(self, texts: list[str]) -> list[list[float]]:
        """批量 OpenAI Embedding"""
        try:
            truncated = [t[:8000] for t in texts]
            response = await self._openai_client.embeddings.create(
                model=self.model,
                input=truncated,
            )
            # 按输入顺序排序
            sorted_data = sorted(response.data, key=lambda x: x.index)
            return [d.embedding for d in sorted_data]
        except Exception as e:
            logger.warning("OpenAI 批量 embedding 失败: %s", e)
            return [self._embed_fallback(t) for t in texts]

    def _embed_local(self, text: str) -> list[float]:
        """本地 sentence-transformers 模型"""
        try:
            emb = self._local_model.encode(text[:8000])
            return emb.tolist()
        except Exception as e:
            logger.warning("本地 embedding 失败: %s", e)
            return self._embed_fallback(text)

    def _embed_fallback(self, text: str) -> list[float]:
        """
        回退 embedding：基于文本 hash 的确定性向量

        为相同文本生成相同的向量（语义上不精确，
        但能保证相同关键词产生相近表示）。
        """
        vec = self._zero_vector()
        # 使用字符二元组生成确定性向量
        text_lower = text.lower()
        for i in range(len(text_lower) - 1):
            bigram = text_lower[i:i+2]
            if bigram.strip():
                idx = int(hashlib.md5(bigram.encode()).hexdigest()[:8], 16) % self.dimension
                vec[idx] += 1.0

        # L2 归一化
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]

        return vec

    def _zero_vector(self) -> list[float]:
        """返回零向量"""
        return [0.0] * self.dimension
