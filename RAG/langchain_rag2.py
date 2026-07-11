"""LangChain RAG —— 混合检索（BM25 + 向量 + RRF 合并）"""
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from rank_bm25 import BM25Okapi
import jieba

# ═══ 1. 文档 ═══
documents = [
    "BERT（Bidirectional Encoder Representations from Transformers）是谷歌2018年提出的预训练语言模型。",
    "它使用Transformer的编码器部分，通过掩码语言模型（MLM）和下一句预测（NSP）任务进行预训练。",
    "BERT-base包含12层Transformer，隐藏维度768，共1.1亿参数。",
    "LoRA（Low-Rank Adaptation）是一种参数高效微调方法，通过在预训练权重旁添加低秩矩阵来适配下游任务。",
    "LoRA的核心思想是冻结原始权重W，只训练两个小矩阵A和B，其中ΔW=BA，秩r远小于原始维度。",
    "RAG（Retrieval-Augmented Generation）结合了信息检索和文本生成，先从知识库检索相关文档，再让LLM基于检索结果生成回答。",
    "Qwen是阿里巴巴通义千问团队开发的大语言模型系列，支持中英文。",
    "Ollama是一个本地化部署大模型的工具，支持一键下载和运行Llama、Qwen等模型。",
    "全量微调（Full Fine-tuning）是传统的迁移学习方法，直接在下游任务数据上更新预训练模型的所有参数。",
    "全量微调相比LoRA，需要更多的计算资源和存储空间，但通常能获得更高的准确率上限。",
    # 【新增】两条专门测试 BM25 和向量各自优缺点的文档
    "BERT-large包含24层Transformer，隐藏维度1024，共3.4亿参数。",
    "在GPU显存有限时，可以使用梯度累积（gradient accumulation）来模拟更大的batch size。",
]

# ═══ 2. 文本分块 ═══
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
)
chunks = splitter.create_documents(documents)
print(f"文档被切成 {len(chunks)} 块\n")

# ═══ 3. 向量索引（BGE + FAISS）═══
embeddings = HuggingFaceEmbeddings(
    model_name="D:/PycharmProjects/LLMle/models/BAAI/bge-small-zh-v1.5",
    model_kwargs={"device": "cuda"},
)
vectorstore = FAISS.from_documents(chunks, embeddings)

# ═══ 4. BM25 索引（关键词）═══
tokenized_docs = [list(jieba.cut(d.page_content)) for d in chunks]
bm25 = BM25Okapi(tokenized_docs)

# ═══ 5. LLM ═══
llm = ChatOllama(model="qwen2.5:7b", temperature=0)

# ═══ 6. Prompt ═══
prompt = PromptTemplate.from_template("""基于以下参考文档回答问题。如果文档中没有相关信息，请直接说"不知道"。回答时引用来源。

参考文档：
{context}

问题：{question}

回答：""")


# ═══ 7. 混合检索函数 ═══
def hybrid_search(query, k_final=3, k_bm25=5, k_vec=5):
    """
    两路并行检索 + RRF 合并
    - k_bm25: BM25 粗筛取几条
    - k_vec: 向量粗筛取几条
    - k_final: 合并后最终输出几条
    """
    # ── 路 1: BM25 关键词检索 ──
    bm25_scores = bm25.get_scores(list(jieba.cut(query)))
    bm25_ranked = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)[:k_bm25]

    # ── 路 2: 向量语义检索 ──
    vec_docs_with_scores = vectorstore.similarity_search_with_score(query, k=k_vec)

    # ── RRF 合并 ──
    rrf_score = {}
    K = 60  # RRF 平滑参数，标准值

    # BM25: 按排名加分
    for rank, (idx, bm25_raw_score) in enumerate(bm25_ranked):
        rrf_score[idx] = rrf_score.get(idx, 0) + 1.0 / (K + rank + 1)

    # 向量: 按排名加分
    for rank, (doc, vec_score) in enumerate(vec_docs_with_scores):
        # 找到这个 doc 在 chunks 里的索引
        for i, c in enumerate(chunks):
            if c.page_content == doc.page_content:
                rrf_score[i] = rrf_score.get(i, 0) + 1.0 / (K + rank + 1)
                break

    # 按 RRF 分数降序排列，取前 k_final
    merged = sorted(rrf_score.items(), key=lambda x: x[1], reverse=True)[:k_final]

    results = []
    for idx, rrf in merged:
        chunk = chunks[idx]
        # 查这个文档在两条路上的排名
        bm25_rank = next((r+1 for r, (i, _) in enumerate(bm25_ranked) if i == idx), None)
        vec_rank = next((r+1 for r, (d, _) in enumerate(vec_docs_with_scores) if d.page_content == chunk.page_content), None)
        results.append((chunk, rrf, bm25_rank, vec_rank))

    return results


# ═══ 8. 交互循环 ═══
print("混合检索 RAG 已就绪（输入 quit 退出）")
print(f"知识库: {len(chunks)} 块 | BM25 + 向量 + RRF 合并\n")

while True:
    q = input("\n你的问题: ").strip()
    if q.lower() == "quit":
        break
    if not q:
        continue

    # 混合检索
    docs = hybrid_search(q, k_final=3)

    # 展示每条文档的 BM25 排名 / 向量排名 / RRF 分数
    print(f"\n检索结果（共 {len(docs)} 条）:")
    for i, (doc, rrf, bm25_r, vec_r) in enumerate(docs):
        bm25_tag = f"BM25 #{bm25_r}" if bm25_r else "BM25 out"
        vec_tag = f"向量 #{vec_r}" if vec_r else "向量 out"
        print(f"  [{i+1}] RRF={rrf:.3f} ({bm25_tag}, {vec_tag})")
        print(f"      {doc.page_content[:70]}...")

    # 拼 prompt + 调 LLM
    context = "\n".join(f"[{i+1}] {d.page_content}" for i, (d, _, _, _) in enumerate(docs))
    final_prompt = prompt.format(context=context, question=q)
    resp = llm.invoke(final_prompt)

    print(f"\n回答: {resp.content}")
