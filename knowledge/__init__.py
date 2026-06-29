"""
知识系统模块
===========
为 Agent 提供向量知识库驱动的能力发现与沉淀。

核心组件：
- schemas:      Milvus 数据模型和集合定义
- embedding:    文本向量化服务（OpenAI / 本地 / 关键词回退）
- store:        Milvus 操作封装（带内存回退，支持开发测试）
- bridge:       KnowledgeBridge — 能力发现→加载→学习的主闭环
- extractor:    从用户交互 / API 文档中提取可复用的知识
"""

__version__ = "0.1.0"
