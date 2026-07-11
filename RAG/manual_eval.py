"""RAG 手动评估 —— 四个指标用 LLM-as-Judge 自己算"""
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
import jieba
import numpy as np

# ═══ 复用你的 RAG 组件 ═══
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

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""])
chunks = splitter.create_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="D:/PycharmProjects/LLMle/models/BAAI/bge-small-zh-v1.5",
    model_kwargs={"device": "cuda"},
)
vectorstore = FAISS.from_documents(chunks, embeddings)
bm25 = BM25Okapi([list(jieba.cut(d.page_content)) for d in chunks])

llm = ChatOllama(model="qwen2.5:7b", temperature=0)

def hybrid_search(query, k_final=3, k_bm25=5, k_vec=5):
    bm25_scores = bm25.get_scores(list(jieba.cut(query)))
    bm25_ranked = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)[:k_bm25]
    vec_docs_with_scores = vectorstore.similarity_search_with_score(query, k=k_vec)
    rrf_score = {}
    for rank, (idx, _) in enumerate(bm25_ranked):
        rrf_score[idx] = rrf_score.get(idx, 0) + 1.0 / (60 + rank + 1)
    for rank, (doc, _) in enumerate(vec_docs_with_scores):
        for i, c in enumerate(chunks):
            if c.page_content == doc.page_content:
                rrf_score[i] = rrf_score.get(i, 0) + 1.0 / (60 + rank + 1)
                break
    merged = sorted(rrf_score.items(), key=lambda x: x[1], reverse=True)[:k_final]
    return [chunks[idx] for idx, _ in merged]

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


# ═══ 评估指标（全部用 LLM-as-Judge）═══

def eval_faithfulness(answer, contexts):
    """回答是否完全来自检索文档？0~1"""
    context_text = "\n---\n".join(contexts)
    prompt = f"""你的任务是判断"回答"中的每一句话是否都能在"参考文档"中找到依据。

参考文档：
{context_text}

回答：
{answer}

打分规则：
- 1.0: 回答中所有陈述都能在文档中找到直接依据
- 0.7: 大部分陈述有依据，个别细节找不到
- 0.5: 大约一半陈述有依据
- 0.3: 只有少量依据
- 0.0: 回答完全来自文档之外，与文档无关

只输出一个数字，不要解释。"""
    resp = llm.invoke(prompt)
    try:
        return float(resp.content.strip())
    except ValueError:
        return 0.5


def eval_answer_relevancy(question, answer):
    """回答是否真的回答了问题？0~1"""
    prompt = f"""判断"回答"是否直接、完整地回答了"问题"。

问题：{question}
回答：{answer}

打分规则：
- 1.0: 完全直接回答了问题，没有跑题
- 0.7: 大部分回答了问题，有一些无关内容
- 0.5: 部分回答了问题，有较多无关内容
- 0.3: 基本没回答到点上
- 0.0: 完全答非所问

只输出一个数字，不要解释。"""
    resp = llm.invoke(prompt)
    try:
        return float(resp.content.strip())
    except ValueError:
        return 0.5


def eval_context_precision(question, contexts):
    """检索到的文档是否都和问题相关？0~1"""
    prompt = f"""判断以下每条"检索文档"是否和"问题"相关（有助回答问题就算相关）。

问题：{question}

检索文档：
"""
    for i, ctx in enumerate(contexts):
        prompt += f"[{i+1}] {ctx[:100]}\n"

    prompt += """\n计算：相关文档数 / 总文档数。
只输出一个数字，不要解释。"""
    resp = llm.invoke(prompt)
    try:
        return float(resp.content.strip())
    except ValueError:
        return 0.5


def eval_context_recall(question, contexts, ground_truth):
    """是否把所有相关文档都找全了？0~1（需要参考 ground_truth 判断）"""
    context_text = "\n---\n".join(contexts)
    prompt = f"""参考"标准答案"里的关键信息点，判断"检索文档"是否覆盖了所有信息点。

问题：{question}
标准答案：{ground_truth}
检索文档：
{context_text}

打分规则：
- 1.0: 检索文档覆盖了标准答案中的所有关键信息
- 0.7: 覆盖了大部分信息，漏了一两个点
- 0.5: 覆盖了大约一半
- 0.3: 只覆盖了少量
- 0.0: 完全没覆盖

只输出一个数字，不要解释。"""
    resp = llm.invoke(prompt)
    try:
        return float(resp.content.strip())
    except ValueError:
        return 0.5


# ═══ 评估数据集 ═══
test_cases = [
    {"question": "什么是LoRA？",
     "ground_truth": "LoRA是一种参数高效微调方法，通过冻结原始权重并在旁添加低秩矩阵BA来适配下游任务，ΔW=BA，秩r远小于原始维度。"},
    {"question": "BERT-base有多少参数？",
     "ground_truth": "BERT-base包含12层Transformer，隐藏维度768，共1.1亿参数。"},
    {"question": "全量微调和LoRA有什么区别？",
     "ground_truth": "全量微调直接更新所有参数需要更多资源但准确率上限更高；LoRA只训练低秩矩阵参数效率高。"},
    {"question": "谁开发了Qwen？",
     "ground_truth": "Qwen是阿里巴巴通义千问团队开发的大语言模型系列。"},
    {"question": "RAG是什么？",
     "ground_truth": "RAG是检索增强生成，结合信息检索和文本生成，先从知识库检索再让LLM基于结果生成回答。"},
]

# ═══ 批量推理 + 评估 ═══
print("RAG 推理 + LLM-as-Judge 评估\n")

results = {"faithfulness": [], "answer_relevancy": [], "context_precision": [], "context_recall": []}

for i, tc in enumerate(test_cases):
    q = tc["question"]
    answer, contexts = ask_rag(q)

    f = eval_faithfulness(answer, contexts)
    a = eval_answer_relevancy(q, answer)
    cp = eval_context_precision(q, contexts)
    cr = eval_context_recall(q, contexts, tc["ground_truth"])

    results["faithfulness"].append(f)
    results["answer_relevancy"].append(a)
    results["context_precision"].append(cp)
    results["context_recall"].append(cr)

    print(f"[{i+1}/5] Q: {q}")
    print(f"      A: {answer[:80]}...")
    print(f"      检索到 {len(contexts)} 条文档")
    print(f"      faithfulness:      {f:.2f}")
    print(f"      answer_relevancy:   {a:.2f}")
    print(f"      context_precision:  {cp:.2f}")
    print(f"      context_recall:     {cr:.2f}")
    print()

# ═══ 总结 ═══
print("=" * 50)
print("平均分")
for metric, scores in results.items():
    avg = np.mean(scores)
    bar = "█" * int(avg * 20)
    print(f"  {metric:<20} {avg:.3f}  {bar}")
