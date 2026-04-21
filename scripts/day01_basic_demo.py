"""
Day 1: RAG 基础 Demo
演示 RAG 的完整流程：加载 → 分块 → 向量化 → 检索 → 生成
"""
import os
from dotenv import load_dotenv

load_dotenv()


def demo_rag_pipeline():
    print("=" * 60)
    print("  RAG 基础 Demo - 完整流程演示")
    print("=" * 60)

    # Step 1: 文档加载
    print("\n[Step 1] 文档加载")
    print("-" * 40)
    sample_docs = [
        "RAG（Retrieval-Augmented Generation）是一种结合检索与生成的技术。"
        "它通过先检索相关文档，再将检索结果作为上下文传递给大语言模型，从而生成更准确的回答。",
        "向量数据库是 RAG 的核心组件之一。它存储文档的向量表示，并支持高效的相似度搜索。"
        "常见的向量数据库包括 Milvus、FAISS、Pinecone 等。",
        "文本嵌入（Embedding）是将文本转换为高维向量的过程。"
        "语义相近的文本在向量空间中距离更近，这是相似度搜索的基础。",
        "RAG 的三大优势：1) 减少幻觉 - 提供真实文档作为依据；"
        "2) 实时性 - 新文档可随时入库；3) 隐私保护 - 私有数据无需上传训练。",
    ]
    for i, doc in enumerate(sample_docs):
        print(f"  文档 {i+1}: {doc[:50]}...")

    # Step 2: 文本分块
    print("\n[Step 2] 文本分块")
    print("-" * 40)
    chunks = []
    for i, doc in enumerate(sample_docs):
        chunk = {
            "content": doc,
            "metadata": {"source": f"doc_{i+1}", "chunk_id": i},
        }
        chunks.append(chunk)
        print(f"  Chunk {i}: {doc[:40]}... | metadata: source=doc_{i+1}")

    # Step 3: 向量化（模拟）
    print("\n[Step 3] 文本向量化（Embedding）")
    print("-" * 40)
    print("  实际项目中会调用 Embedding API，将文本转为向量")
    print("  例如: OpenAI text-embedding-3-small → 1536 维向量")
    print("  或本地模型: BGE-m3 → 1024 维向量")
    print("  这里用随机向量模拟演示...")

    import numpy as np

    np.random.seed(42)
    dim = 128
    vectors = [np.random.randn(dim).tolist() for _ in chunks]
    for i, vec in enumerate(vectors):
        print(f"  Chunk {i} → 向量维度: {len(vec)}, 前5维: {vec[:5]}")

    # Step 4: 相似度检索（模拟）
    print("\n[Step 4] 相似度检索")
    print("-" * 40)
    query = "RAG 有什么优势？"
    print(f"  用户提问: {query}")

    query_vec = np.random.randn(dim)

    def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    scores = [cosine_similarity(query_vec, np.array(v)) for v in vectors]
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    print(f"\n  检索结果 (Top-3):")
    for rank, (idx, score) in enumerate(ranked[:3]):
        print(f"  #{rank+1} Chunk {idx} (相似度: {score:.4f}): {chunks[idx]['content'][:60]}...")

    # Step 5: Prompt 拼接 + 生成
    print("\n[Step 5] Prompt 拼接 + LLM 生成")
    print("-" * 40)
    context = "\n".join([chunks[idx]["content"] for idx, _ in ranked[:3]])
    prompt = f"""基于以下参考文档回答问题。如果文档中没有相关信息，请回答"根据提供的信息无法回答"。

参考文档：
{context}

问题：{query}

回答："""
    print(f"  拼接后的 Prompt:")
    print(f"  {'-' * 36}")
    for line in prompt.split("\n"):
        print(f"  {line}")
    print(f"  {'-' * 36}")
    print(f"\n  → 将此 Prompt 发送给 LLM 即可生成回答")
    print(f"  → 实际项目中使用 OpenAI API / 本地模型生成")

    # 总结
    print("\n" + "=" * 60)
    print("  RAG 完整流程总结")
    print("=" * 60)
    print("""
  ① 文档加载  → 读取 PDF/MD/TXT 等原始文档
  ② 文本分块  → 将长文档切分为合适大小的 chunk
  ③ 向量化    → 将 chunk 转为向量（Embedding）
  ④ 向量存储  → 存入向量数据库（Milvus/FAISS）
  ⑤ 相似度检索 → 用户提问 → 检索 Top-K 相关 chunk
  ⑥ 生成回答  → 拼接 Prompt → LLM 生成最终回答

  RAG 三大优势：
  ✅ 减少幻觉 - 有真实文档作为依据
  ✅ 实时性   - 新文档随时入库即可检索
  ✅ 隐私保护 - 私有数据无需上传训练
    """)


if __name__ == "__main__":
    demo_rag_pipeline()
