"""最小 RAG —— 五步走：分块 → 向量化 → 建索引 → 检索 → 生成"""
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import faiss

# ═══ 配置 ═══
DOCS = [
    "BERT（Bidirectional Encoder Representations from Transformers）是谷歌2018年提出的预训练语言模型。",
    "它使用Transformer的编码器部分，通过掩码语言模型（MLM）和下一句预测（NSP）任务进行预训练。",
    "BERT-base包含12层Transformer，隐藏维度768，共1.1亿参数。",
    "LoRA（Low-Rank Adaptation）是一种参数高效微调方法，通过在预训练权重旁添加低秩矩阵来适配下游任务。",
    "LoRA的核心思想是冻结原始权重W，只训练两个小矩阵A和B，其中ΔW=BA，秩r远小于原始维度。",
    "RAG（Retrieval-Augmented Generation）结合了信息检索和文本生成，先从知识库检索相关文档，再让LLM基于检索结果生成回答。",
    "Qwen是阿里巴巴通义千问团队开发的大语言模型系列，支持中英文。",
    "Ollama是一个本地化部署大模型的工具，支持一键下载和运行Llama、Qwen等模型。",
    "今天天气很好，适合出去散步。",
]

# ═══ Step 1: 文本分块（简单按句号分）═══
chunks = []
for doc in DOCS:
    for sent in doc.replace("。", "。<SPLIT>").split("<SPLIT>"):
        sent = sent.strip()
        if sent:
            chunks.append(sent)
print(f"分块数: {len(chunks)}")

# ═══ Step 2: 向量化（用 BGE 做语义匹配）═══
model = SentenceTransformer("D:/PycharmProjects/LLMle/models/BAAI/bge-small-zh-v1.5")

chunk_embeddings = model.encode(chunks, normalize_embeddings=True)
print(f"向量维度: {chunk_embeddings.shape}")

# ═══ Step 3: 建 FAISS 索引 ═══
dim = chunk_embeddings.shape[1]
index = faiss.IndexFlatIP(dim)  # 内积，向量已归一化所以等价余弦相似度
index.add(chunk_embeddings)
print(f"索引大小: {index.ntotal}")

# ═══ Step 4: 检索 ═══
query = "许明扬是谁"
query_vec = model.encode([query], normalize_embeddings=True)
D, I = index.search(query_vec, k=3)
retrieved = [chunks[i] for i in I[0]]
print(f"\n查询: {query}")
print(f"检索到的 top-3 文档:")
for i, (doc, score) in enumerate(zip(retrieved, D[0])):
    print(f"  [{i+1}] (相似度={score:.3f}) {doc}")

# ═══ Step 5: 拼 prompt + LLM 生成 ═══
context = "\n".join(retrieved)
prompt = f"""基于以下参考文档回答问题。如果文档中没有相关信息，请直接说"不知道"。

参考文档：
{context}

问题：{query}

回答："""

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
resp = client.chat.completions.create(
    model="qwen2.5:7b",
    messages=[{"role": "user", "content": prompt}],
    temperature=0,
)
print(f"\nRAG 回答:\n{resp.choices[0].message.content}")
