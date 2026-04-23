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
├── scripts/                  # 学习脚本（按章节递进）
│   └── 01_langchain_example.py  # Ch1: 基于 LangChain 的 RAG 最小示例
├── data/                     # 示例数据
│   ├── C1/markdown/          # Markdown 文档
│   ├── C2/pdf/               # PDF 文档
│   ├── C3/                   # 图片、Excel、PDF 等
│   └── C8/                   # 菜谱等结构化数据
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
├── rag/                      # uv 虚拟环境（已加入 .gitignore）
├── .env                      # 环境变量（真实密钥，已加入 .gitignore）
├── .env.example              # 环境变量模板（占位符，可提交到 Git）
├── .gitignore                # Git 忽略规则
├── .vscode/settings.json     # IDE Python 解释器配置
├── requirements.txt          # Python 依赖清单
└── README.md                 # 项目说明
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/PokerFaceWen/AIR-Lesson.git
cd AIR-Lesson
```

### 2. 安装 uv 并创建虚拟环境

本项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 虚拟环境和依赖，相比 conda 更快更轻量。

```bash
# 安装 uv（macOS/Linux）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建虚拟环境（Python 3.12.7）
uv venv rag --python 3.12.7

# 激活虚拟环境
source rag/bin/activate
```

### 3. 安装依赖

```bash
uv pip install -r requirements.txt --python ./rag/bin/python
```

### 4. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的真实 API Key 和数据库配置
```

| 变量 | 说明 | 示例 |
|------|------|------|
| `OPENAI_API_KEY` | OpenAI API 密钥 | `sk-...` |
| `SILICONFLOW_API_KEY` | SiliconFlow API 密钥 | `sk-...` |
| `NEO4J_URI` | Neo4j 图数据库地址 | `bolt://localhost:7687` |
| `NEO4J_USER` | Neo4j 用户名 | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j 密码 | `your-password` |
| `MILVUS_HOST` | Milvus 向量数据库地址 | `localhost` |
| `MILVUS_PORT` | Milvus 端口 | `19530` |
| `HF_TOKEN` | HuggingFace Token（可选，加速模型下载） | `hf_...` |

### 5. 运行 RAG 示例

```bash
source rag/bin/activate
python scripts/01_langchain_example.py
```

## 技术栈

| 类别 | 技术 | 用途 |
|------|------|------|
| RAG 框架 | LangChain / LlamaIndex | 编排 RAG 流程 |
| LLM | DeepSeek-V3.2 (via SiliconFlow) | 生成回答 |
| Embedding | BAAI/bge-small-zh-v1.5 | 中文文本向量化 |
| 向量数据库 | Milvus / Chroma / FAISS | 存储和检索文档向量 |
| 图数据库 | Neo4j | 知识图谱存储 |
| 环境管理 | uv | Python 虚拟环境与依赖管理 |

## 学习路线

| 阶段 | 主题 | 对应模块 |
|------|------|---------|
| 第一周 | 数据与向量化 | `loaders/` `splitters/` `embeddings/` |
| 第二周 | 进阶检索 | `retrievers/` `rerankers/` `graph/` |
| 第三周 | 生成与部署 | `generators/` `api/` `evals/` |

---

## 学习笔记

### 一、环境搭建踩坑记录

#### 1. uv vs conda：为什么选择 uv

| 对比项 | uv | conda |
|--------|-----|-------|
| 环境位置 | 项目目录内 `rag/` | 集中存放 `/opt/miniconda3/envs/` |
| 包安装速度 | ⚡ 极快（Rust 编写，并行下载） | 🐢 较慢（Python 编写，串行解析） |
| 依赖解析 | 更精确，冲突更少 | 历史遗留问题多，容易冲突 |
| 磁盘占用 | 较小（软链接共享主 Python） | 较大（每个环境独立安装） |
| 非 Python 包 | ❌ 不支持（如 C 库需系统安装） | ✅ 支持（如 CUDA、MKL 等） |
| 适合场景 | 纯 Python 项目（如本 RAG 项目） | 需要 C/CUDA 等非 Python 依赖的项目 |

> **结论**：纯 Python 项目用 uv 体验更好；需要 GPU/CUDA 时再考虑 conda。

#### 2. IDE 运行按钮总是用 base 环境的问题

**原因**：项目缺少 `.vscode/settings.json` 指定 Python 解释器，IDE 默认使用 base 环境。

**解决**：创建 `.vscode/settings.json`：

```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/rag/bin/python",
  "python.terminal.activateEnvironment": true,
  "python.terminal.activateEnvInCurrentTerminal": true,
  "python.envFile": "${workspaceFolder}/.env"
}
```

- `${workspaceFolder}` 是动态变量，指向当前工作区根目录，比绝对路径更可移植
- 修改后需 `Cmd+Shift+P` → `Reload Window` 重新加载 IDE

#### 3. `python` 命令 alias 覆盖虚拟环境的问题

**现象**：激活 rag 环境后 `which python` 仍指向 `/usr/bin/python3`。

**原因**：`~/.zshrc` 中有 `alias python=/usr/bin/python3`，alias 优先级高于 PATH。

**解决**：删除 `.zshrc` 中的 alias 行，`source ~/.zshrc` 后重新激活环境。

> **Shell 执行优先级**：alias > function > PATH 查找

#### 4. conda 自动激活 base 的问题

**现象**：每次打开终端都出现 `(base)` 标识。

**解决**：

```bash
conda config --set auto_activate_base false
```

设置后新终端不再自动激活 base，需要时手动 `conda activate xxx`。

#### 5. `.env.example` vs `.env` 的安全规范

| 文件 | 内容 | 是否提交 Git |
|------|------|-------------|
| `.env.example` | 变量名 + 占位符 | ✅ 提交（模板文档） |
| `.env` | 变量名 + 真实密钥 | ❌ 不提交（已在 .gitignore） |

> **规则**：`.env.example` 放占位符（公开），`.env` 放真实值（不提交）。如果密钥已泄露到 Git 历史，应立即重新生成新密钥。

---

### 二、RAG 核心概念

#### RAG 四步流程

```
数据准备 → 索引构建 → 检索优化 → 生成集成
```

| 步骤 | 做什么 | 对应代码 |
|------|--------|---------|
| 数据准备 | 加载文档 → 切分成小块 | `UnstructuredMarkdownLoader` + `RecursiveCharacterTextSplitter` |
| 索引构建 | 文本块 → 嵌入模型 → 向量 → 存入向量数据库 | `HuggingFaceEmbeddings` + `InMemoryVectorStore` |
| 检索优化 | 用户问题 → 向量化 → 相似度搜索 → 取 top-k | `vectorstore.similarity_search(question, k=3)` |
| 生成集成 | 检索结果 + 问题 → Prompt 模板 → LLM → 回答 | `ChatPromptTemplate` + `ChatOpenAI` + LCEL 链 |

#### 关键组件详解

**1. 文本分块（Chunking）**

- 为什么分块？嵌入模型有输入长度限制；检索粒度越细越精准；LLM 上下文窗口有限
- `RecursiveCharacterTextSplitter` 按 `"\n\n" → "\n" → " " → ""` 递归切分，在自然边界断开
- 默认：`chunk_size=1000`（每块最多 1000 字符），`chunk_overlap=200`（相邻块重叠 200 字符）

**2. 嵌入模型（Embedding）**

- `BAAI/bge-small-zh-v1.5`：北京智源研究院的中文嵌入模型，~95MB，适合中文语义检索
- 将文本转为高维向量，语义相近的文本向量距离也近
- `normalize_embeddings=True`：L2 归一化后可用余弦相似度，效果更稳定
- 首次运行从 HuggingFace 下载到 `~/.cache/huggingface/hub/`，后续从本地缓存加载

**3. 向量数据库**

- `InMemoryVectorStore`：内存存储，进程结束即丢失，仅用于演示
- 生产环境应换用 Chroma、FAISS、Milvus 等持久化方案

**4. LCEL（LangChain Expression Language）**

- `prompt | llm` 管道语法，等价于 `prompt.invoke(...) → llm.invoke(...)`
- 相比 `llm.invoke(prompt.format(...))`，LCEL 保留了消息角色结构（system/user）
- 支持 `.stream()`（流式输出）、`.batch()`（批量调用）等高级用法

**5. ChatOpenAI 参数**

| 参数 | 说明 | 建议值 |
|------|------|--------|
| `temperature` | 生成随机性，0.0=确定性，1.0=高随机 | 学习/调试 0.0~0.3，创意 0.7~1.0 |
| `max_tokens` | 单次生成最大 token 数 | 问答场景 4096 足够 |
| `base_url` | API 地址，兼容 OpenAI 接口即可 | SiliconFlow: `https://api.siliconflow.cn/v1` |

---

### 三、AIMessage 输出解读

运行脚本后，`answer.model_dump_json(indent=2)` 输出的 AIMessage 包含以下关键字段：

| 字段 | 说明 |
|------|------|
| `content` | LLM 生成的回答文本（最核心） |
| `response_metadata.model_name` | 实际使用的模型名称 |
| `response_metadata.finish_reason` | 停止原因：`stop`=正常完成，`length`=达到上限被截断 |
| `usage_metadata.input_tokens` | 输入 token 数（问题 + 检索上下文） |
| `usage_metadata.output_tokens` | 输出 token 数（LLM 回答） |
| `usage_metadata.total_tokens` | 总计 token 数 |
| `usage_metadata.input_token_details.cache_read` | 命中缓存的 token 数（缓存命中费用更低） |
| `tool_calls` | 工具调用列表（未使用工具时为空） |
| `additional_kwargs.refusal` | 模型是否拒绝回答（`None`=未拒绝） |

> 💡 `cache_read` 占比高说明上下文大量命中了 API 提供商的缓存，输入 token 按缓存价格计费，成本更低。

---

### 四、Python 工程实践要点

#### 1. 项目内路径处理

```python
SCRIPT_DIR = Path(__file__).resolve().parent      # 脚本所在目录
PROJECT_ROOT = SCRIPT_DIR.parent                   # 项目根目录
file_path = str(PROJECT_ROOT / "data/xxx")         # 拼接数据文件路径
```

基于 `__file__` 动态计算路径，无论从哪个目录运行脚本都能正确定位文件。避免使用 `../../` 相对路径。

#### 2. 环境变量管理

```python
from dotenv import load_dotenv
load_dotenv()                    # 从 .env 文件加载
api_key = os.getenv("API_KEY")   # 读取环境变量
```

#### 3. uv 常用命令速查

```bash
# 创建环境
uv venv rag --python 3.12.7

# 激活环境
source rag/bin/activate

# 安装包
uv pip install <package> --python ./rag/bin/python

# 从 requirements.txt 安装
uv pip install -r requirements.txt --python ./rag/bin/python

# 查看已安装的包
uv pip list --python ./rag/bin/python

# 卸载包
uv pip uninstall <package> --python ./rag/bin/python
```

---

## 致谢

- 原始教程：[datawhalechina/all-in-rag](https://github.com/datawhalechina/all-in-rag)
- Datawhale 社区提供的开源学习资源
