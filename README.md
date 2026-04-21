# All-in-RAG

> 从理论到实践的 RAG 全栈学习教程，基于 [datawhalechina/all-in-rag](https://github.com/datawhalechina/all-in-rag) 项目

## 项目简介

RAG（Retrieval-Augmented Generation，检索增强生成）是一种结合检索与生成的技术：先从知识库中检索相关文档，再将检索结果作为上下文传递给大语言模型，从而生成更准确的回答。

本项目通过 **21 天渐进式学习**，从零搭建一个完整的 RAG 系统，覆盖从文档加载到评估优化的全流程。

### RAG 三大优势

- **减少幻觉** — 提供真实文档作为依据，避免 LLM 凭空编造
- **实时性** — 新文档随时入库即可检索，无需重新训练模型
- **隐私保护** — 私有数据无需上传训练，本地部署即可使用

## RAG 核心流程

```
文档加载 → 文本分块 → 向量化(Embedding) → 向量存储 → 相似度检索 → 生成回答
```

## 项目结构

```
All-in-RAG/
├── scripts/                  # 学习脚本（按天数递进）
│   └── day01_basic_demo.py   # Day 1: RAG 基础 Demo（模拟全流程）
├── src/                      # 核心源码（模块化实现）
│   ├── loaders/              # 文档加载：读取 PDF/MD/TXT 等原始文档
│   ├── splitters/            # 文本分块：将长文档切分为合适大小的 chunk
│   ├── embeddings/           # 向量化：将文本转换为高维向量
│   ├── retrievers/           # 检索：根据用户提问检索相关文档块
│   ├── rerankers/            # 重排序：对检索结果精排，提高质量
│   ├── generators/           # 生成：拼接 Prompt → 调用 LLM 生成回答
│   ├── graph/                # 知识图谱：Neo4j 存储实体关系，增强检索
│   ├── evals/                # 评估：衡量 RAG 系统回答质量
│   └── api/                  # 对外服务：FastAPI 封装为 Web 接口
├── tests/                    # 测试代码
├── .env.example              # 环境变量模板
├── .gitignore                # Git 忽略规则
├── requirements.txt          # Python 依赖清单
└── README.md                 # 项目说明
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/PokerFaceWen/AIR-Lesson.git
cd AIR-Lesson
```

### 2. 创建虚拟环境

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的真实 API Key 和数据库配置
```

| 变量 | 说明 | 示例 |
|------|------|------|
| `OPENAI_API_KEY` | OpenAI API 密钥 | `sk-...` |
| `NEO4J_URI` | Neo4j 图数据库地址 | `bolt://localhost:7687` |
| `NEO4J_USER` | Neo4j 用户名 | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j 密码 | `your-password` |
| `MILVUS_HOST` | Milvus 向量数据库地址 | `localhost` |
| `MILVUS_PORT` | Milvus 端口 | `19530` |

### 5. 运行 Day 1 Demo

```bash
python scripts/day01_basic_demo.py
```

该脚本使用模拟数据演示 RAG 的完整流程，无需任何 API Key 即可运行。

## 技术栈

| 类别 | 技术 | 用途 |
|------|------|------|
| RAG 框架 | LangChain | 编排 RAG 流程 |
| LLM | OpenAI GPT | 生成回答 / 文本向量化 |
| 向量数据库 | Milvus | 存储和检索文档向量 |
| 图数据库 | Neo4j | 知识图谱存储 |
| Embedding | sentence-transformers | 本地向量化模型 |
| Web 框架 | FastAPI + Uvicorn | 对外提供 API 服务 |
| 评估 | RAGAS | RAG 系统质量评估 |
| 中文处理 | jieba | 中文分词 |
| 混合检索 | rank-bm25 | BM25 关键词检索 |

## 学习路线

| 阶段 | 主题 | 对应模块 |
|------|------|---------|
| 第一周 | 数据与向量化 | `loaders/` `splitters/` `embeddings/` |
| 第二周 | 进阶检索 | `retrievers/` `rerankers/` `graph/` |
| 第三周 | 生成与部署 | `generators/` `api/` `evals/` |

## 致谢

- 原始教程：[datawhalechina/all-in-rag](https://github.com/datawhalechina/all-in-rag)
- Datawhale 社区提供的开源学习资源
