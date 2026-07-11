"""RAGAS 评估 —— 给混合检索 RAG 打分"""
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# ═══ 导入你已有的 RAG 组件（和混合检索脚本完全一样）═══
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
import jieba

# ── 文档 ──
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
]

# ── 分块 + 向量索引 + BM25 ──
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""])
chunks = splitter.create_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="D:/PycharmProjects/LLMle/models/BAAI/bge-small-zh-v1.5",
    model_kwargs={"device": "cuda"},
)
vectorstore = FAISS.from_documents(chunks, embeddings)
bm25 = BM25Okapi([list(jieba.cut(d.page_content)) for d in chunks])

# ── LLM ──
llm = ChatOllama(model="qwen2.5:7b", temperature=0)

# ── 混合检索（和之前完全一样）──
def hybrid_search(query, k_final=3, k_bm25=5, k_vec=5):
    bm25_scores = bm25.get_scores(list(jieba.cut(query)))
    bm25_ranked = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)[:k_bm25]
    vec_docs_with_scores = vectorstore.similarity_search_with_score(query, k=k_vec)
    rrf_score = {}
    K = 60
    for rank, (idx, _) in enumerate(bm25_ranked):
        rrf_score[idx] = rrf_score.get(idx, 0) + 1.0 / (K + rank + 1)
    for rank, (doc, _) in enumerate(vec_docs_with_scores):
        for i, c in enumerate(chunks):
            if c.page_content == doc.page_content:
                rrf_score[i] = rrf_score.get(i, 0) + 1.0 / (K + rank + 1)
                break
    merged = sorted(rrf_score.items(), key=lambda x: x[1], reverse=True)[:k_final]
    return [chunks[idx] for idx, _ in merged]

# ── RAG 问答函数 ──
def ask_rag(question):
    docs = hybrid_search(question)
    context = "\n".join(d.page_content for d in docs)
    prompt = f"""基于以下参考文档回答问题。不要添加文档以外的信息。

参考文档：
{context}

问题：{question}

回答："""
    resp = llm.invoke(prompt)
    return resp.content, [d.page_content for d in docs]


# ═══ 评估数据集 ═══
# 每个问题配一个 ground_truth（参考答案），用来算 context_recall
test_cases = [
    {
        "question": "什么是LoRA？",
        "ground_truth": "LoRA是一种参数高效微调方法，通过冻结原始权重并在旁添加低秩矩阵BA来适配下游任务，其中ΔW=BA，秩r远小于原始维度。",
    },
    {
        "question": "BERT-base有多少参数？",
        "ground_truth": "BERT-base包含12层Transformer，隐藏维度768，共1.1亿参数。",
    },
    {
        "question": "全量微调和LoRA有什么区别？",
        "ground_truth": "全量微调直接更新所有参数，需要更多资源但准确率上限更高；LoRA只训练低秩矩阵，参数效率高。",
    },
    {
        "question": "谁开发了Qwen？",
        "ground_truth": "Qwen是阿里巴巴通义千问团队开发的大语言模型系列。",
    },
    {
        "question": "RAG是什么？",
        "ground_truth": "RAG是检索增强生成，结合了信息检索和文本生成，先从知识库检索相关文档再让LLM基于检索结果生成回答。",
    },
]

# ═══ 批量推理 + 生成评估数据 ═══
questions, answers, contexts_list, ground_truths = [], [], [], []

print("运行 RAG 推理（5 个问题）...")
for i, tc in enumerate(test_cases):
    q = tc["question"]
    answer, contexts = ask_rag(q)
    questions.append(q)
    answers.append(answer)
    contexts_list.append(contexts)
    ground_truths.append(tc["ground_truth"])
    print(f"  [{i+1}/5] Q: {q}")
    print(f"       A: {answer[:60]}...")
    print(f"       Contexts: {len(contexts)} 条")
    print()

# ═══ RAGAS 评估 ═══
print("=" * 60)
print("RAGAS 评估中...")

# 包装 LLM 和 embedding 给 ragas 用（ragas 内部会用 LLM 做 faithfulness 判断）
ragas_llm = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

eval_dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts_list,
    "ground_truth": ground_truths,
})

# 跑四个核心指标
result = evaluate(
    eval_dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=ragas_llm,
    embeddings=ragas_embeddings,
)

# ═══ 打印结果 ═══
df = result.to_pandas()
print()
print("=" * 70)
print("RAGAS 评估报告")
print("=" * 70)
for _, row in df.iterrows():
    print(f"\n问题: {row['question']}")
    print(f"回答: {row['answer'][:80]}...")
    print(f"  faithfulness      (回答是否只基于文档): {row['faithfulness']:.3f}")
    print(f"  answer_relevancy   (回答和问题相关度): {row['answer_relevancy']:.3f}")
    print(f"  context_precision  (检索结果是否相关): {row['context_precision']:.3f}")
    print(f"  context_recall     (是否找全了相关文档): {row['context_recall']:.3f}")

print(f"\n平均分:")
avg = df[["faithfulness", "answer_relevancy", "context_precision", "context_recall"]].mean()
for col in avg.index:
    bar = "█" * int(avg[col] * 20)
    print(f"  {col:<20} {avg[col]:.3f}  {bar}")
