"""
01_langchain_example.py
基于 LangChain 框架的 RAG（检索增强生成）最小示例

RAG 的核心流程共四步：
  1. 数据准备 —— 加载文档并切分成小块
  2. 索引构建 —— 将文本块用嵌入模型转为向量，存入向量数据库
  3. 检索优化 —— 根据用户问题，从向量数据库中检索最相关的文本块
  4. 生成集成 —— 将检索到的文本块作为上下文，连同问题一起交给 LLM 生成回答

本脚本按此流程逐步实现，最终实现"向本地 Markdown 文档提问"的功能。
"""

# ============================================================
# 第 0 步：导入依赖 & 初始化配置
# ============================================================

import os
from pathlib import Path

# HuggingFace 镜像设置：国内网络访问 HuggingFace 可能很慢或无法连接，
# 取消下面这行注释即可使用国内镜像 hf-mirror.com 加速模型下载
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# load_dotenv() 会从项目根目录的 .env 文件中读取环境变量（如 API Key），
# 加载后就可以通过 os.getenv("XXX") 获取，避免在代码中硬编码密钥
from dotenv import load_dotenv

# UnstructuredMarkdownLoader：LangChain 的文档加载器之一，
# 用于将 Markdown 文件解析为 LangChain 的 Document 对象
# （每个 Document 包含 page_content 文本 + metadata 元数据）
from langchain_community.document_loaders import UnstructuredMarkdownLoader

# RecursiveCharacterTextSplitter：递归字符文本分割器，
# 它会按 "\n\n" → "\n" → " " → "" 的优先级递归切分文本，
# 尽量在段落、句子等自然边界处断开，保持语义完整性
from langchain_text_splitters import RecursiveCharacterTextSplitter

# HuggingFaceEmbeddings：调用 HuggingFace 上的嵌入模型，
# 将文本转换为高维向量（如 512 维），语义相近的文本向量距离也近
from langchain_huggingface import HuggingFaceEmbeddings

# InMemoryVectorStore：内存向量数据库，仅用于演示。
# 生产环境应换用 Chroma、FAISS、Milvus 等持久化向量数据库
from langchain_core.vectorstores import InMemoryVectorStore

# ChatPromptTemplate：聊天提示词模板，定义发送给 LLM 的消息格式，
# 支持用 {variable} 占位符动态填充内容
from langchain_core.prompts import ChatPromptTemplate

# ChatOpenAI：LangChain 封装的 OpenAI 兼容聊天模型接口，
# 通过 base_url 参数可以对接任何兼容 OpenAI API 的服务（如 SiliconFlow）
from langchain_openai import ChatOpenAI

# 从 .env 文件加载环境变量到 os.environ 中
load_dotenv()

# ============================================================
# 第 1 步：数据准备 —— 加载文档并切分
# ============================================================

# 使用 Path 动态计算项目根目录，避免相对路径在不同工作目录下失效
# __file__ 是当前脚本的绝对路径，.parent 向上一级就是项目根目录
SCRIPT_DIR = Path(__file__).resolve().parent      # scripts/
PROJECT_ROOT = SCRIPT_DIR.parent                   # All-in-RAG/
markdown_path = str(PROJECT_ROOT / "data/C1/markdown/easy-rl-chapter1.md")

# 加载 Markdown 文件为 Document 对象列表
# 每个 Document 有两个字段：
#   - page_content: 文本内容（str）
#   - metadata: 元数据（dict），如文件路径、页码等
loader = UnstructuredMarkdownLoader(markdown_path)
docs = loader.load()

# 文本分块（Chunking）
# 为什么需要分块？因为：
#   1. 嵌入模型有输入长度限制，太长的文本会被截断
#   2. 检索粒度越细，召回的上下文越精准
#   3. LLM 上下文窗口有限，只需送入相关片段而非整篇文档
#
# RecursiveCharacterTextSplitter 默认参数：
#   - chunk_size=1000：每块最多 1000 个字符
#   - chunk_overlap=200：相邻块之间重叠 200 个字符，避免语义在边界处断裂
text_splitter = RecursiveCharacterTextSplitter()
chunks = text_splitter.split_documents(docs)

# ============================================================
# 第 2 步：索引构建 —— 文本向量化并存入向量数据库
# ============================================================

# 初始化嵌入模型
# model_name: HuggingFace 上的模型标识符
#   bge-small-zh-v1.5 是北京智源研究院发布的中文嵌入模型，
#   体积小（~95MB）、速度快，适合中文语义检索场景
# model_kwargs['device']: 运行设备，'cpu' 表示用 CPU 推理
#   如果有 GPU 可改为 'cuda' 加速
# encode_kwargs['normalize_embeddings']: 对输出向量做 L2 归一化，
#   归一化后可用余弦相似度代替欧氏距离，效果更稳定
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# 构建内存向量数据库
# InMemoryVectorStore 将所有向量存在内存中，进程结束即丢失
# add_documents() 内部流程：
#   1. 对每个 chunk 的 page_content 调用 embeddings.embed_query() 生成向量
#   2. 将 (向量, 文档) 对存入内存索引
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(chunks)

# ============================================================
# 第 3 步：检索优化 —— 根据问题检索相关文档
# （本示例使用最基础的相似度检索，后续章节会介绍更高级的检索策略）
# ============================================================

# 提示词模板：定义发送给 LLM 的指令格式
# {context} 占位符：检索到的相关文档内容
# {question} 占位符：用户提出的问题
# 模板中的约束指令（"完全基于上下文"、"无法回答则告知"）用于减少幻觉
prompt = ChatPromptTemplate.from_template("""请根据下面提供的上下文信息来回答问题。
请确保你的回答完全基于这些上下文。
如果上下文中没有足够的信息来回答问题，请直接告知："抱歉，我无法根据提供的上下文找到相关信息来回答此问题。"

上下文:
{context}

问题: {question}

回答:"""
                                          )

# ============================================================
# 第 4 步：生成集成 —— 配置 LLM 并构建 RAG 链
# ============================================================

# 配置大语言模型
# model: 模型标识符，这里使用 SiliconFlow 平台上的 DeepSeek-V3.2
# temperature: 控制生成的随机性，0.0=确定性输出，1.0=高随机性
#   学习/调试时建议 0.0~0.3，创意写作时建议 0.7~1.0
# max_tokens: 单次生成的最大 token 数，4096 足够大多数问答场景
# api_key: 从环境变量读取，避免硬编码泄露
# base_url: SiliconFlow 的 API 地址，兼容 OpenAI 接口格式
llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-V3.2",
    temperature=0.7,
    max_tokens=4096,
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1"
)

# 用户查询
question = "文中举了哪些例子？"

# 从向量数据库中检索与问题最相似的 k 个文档块
# similarity_search() 内部流程：
#   1. 将 question 用同一个嵌入模型转为向量
#   2. 在向量数据库中计算与所有存储向量的相似度
#   3. 返回相似度最高的 k 个 Document
# k=3: 返回最相关的 3 个文本块
retrieved_docs = vectorstore.similarity_search(question, k=3)

# 将检索到的多个文档块拼接为一段连续文本，作为上下文
# doc.page_content 取每个文档的文本内容
# "\n\n" 分隔，保持段落间的视觉分隔
docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

# 使用 LCEL（LangChain Expression Language）构建处理链
# prompt | llm 是 LangChain 的管道语法，等价于：
#   1. prompt.invoke({"question": ..., "context": ...}) → 生成 ChatPromptValue
#   2. llm.invoke(chat_prompt_value) → 生成 AIMessage
# 相比手动 llm.invoke(prompt.format(...))，LCEL 保留了消息的角色结构（system/user），
# 并且支持 .stream()、.batch() 等高级用法
chain = prompt | llm

# 执行 RAG 链：将问题和检索到的上下文一起传给 LLM 生成回答
# 返回的 answer 是一个 AIMessage 对象，包含：
#   - content: 回答文本
#   - response_metadata: 模型名称、token 用量等元数据
#   - usage_metadata: 输入/输出 token 详细统计
answer = chain.invoke({"question": question, "context": docs_content})

# model_dump_json(indent=2) 将 AIMessage 序列化为缩进格式化的 JSON 字符串
# 比 print(answer) 的堆叠输出可读性好得多，方便查看所有字段
print(answer.model_dump_json(indent=2))
