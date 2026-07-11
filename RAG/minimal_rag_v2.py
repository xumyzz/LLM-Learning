"""最小 RAG v3 —— 交互式 + 引用溯源 + 相似度阈值 + 代词消解"""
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
SIMILARITY_THRESHOLD = 0.5
TOP_K = 3

# ═══ Step 1: 分块 ═══
chunks = []
for doc in DOCS:
    for sent in doc.replace("。", "。<SPLIT>").split("<SPLIT>"):
        sent = sent.strip()
        if sent:
            chunks.append(sent)

# ═══ Step 2+3: 向量化 + 建索引 ═══
model = SentenceTransformer("D:/PycharmProjects/LLMle/models/BAAI/bge-small-zh-v1.5")
embeddings = model.encode(chunks, normalize_embeddings=True)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

# ═══ Step 4: 检索函数 ═══
def retrieve(query):
    q_vec = model.encode([query], normalize_embeddings=True)
    scores, ids = index.search(q_vec, TOP_K)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if score >= SIMILARITY_THRESHOLD:
            results.append((chunks[idx], score))
    return results

# ═══ LLM 客户端 ═══
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# ═══ 【新增 v3】代词消解函数 ═══
def rewrite_query(query, history):
    """如果历史中有对话，让 LLM 把"它""这个"等代词替换成具体实体名"""
    if not history:
        return query, query  # 第一轮不改写

    # 取最近两轮历史作为上下文
    history_context = "\n".join(
        f"用户：{h['q']}\n助手：{h['a'][:100]}" for h in history[-2:]
    )
    rewrite_prompt = f"""对话历史：
{history_context}

当前问题：{query}

任务：把问题中的代词（"它""这个""那个""他""她""其""该"）替换成对话历史中出现过的具体实体名。其余文字一个标点都不许改。

直接返回改写后的问题。"""

    rewritten = client.chat.completions.create(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": rewrite_prompt}],
        temperature=0,
        max_tokens=64,
    ).choices[0].message.content.strip()
    return query, rewritten  # 返回原始和改写后两个版本


# ═══ 交互循环 ═══
print("RAG 问答系统已就绪（输入 quit 退出）\n")
print(f"知识库文档数: {len(chunks)}")
print(f"相似度阈值: {SIMILARITY_THRESHOLD}")
print("-" * 50)

history = []

while True:
    query = input("\n你的问题: ").strip()
    if query.lower() == "quit":
        break
    if not query:
        continue

    # ── 【新增 v3】代词消解：把 "它" 补全为实体名 ──
    original_q, rewritten_q = rewrite_query(query, history)
    if original_q != rewritten_q:
        print(f"  [改写] \"{original_q}\"  →  \"{rewritten_q}\"")
    search_query = rewritten_q

    # 检索
    results = retrieve(search_query)

    if not results:
        print(f"\n[系统] 知识库中没有相关信息，不调用 LLM。")
        print(f"（改写后查询 \"{search_query}\" 的最高相似度低于阈值 {SIMILARITY_THRESHOLD}）")
        # 【修改】即使检索失败也保存历史，否则下一轮追问无法消解
        history.append({"q": original_q, "a": "[系统未找到相关信息]"})
        continue

    # 拼 prompt（含多轮历史 + 来源标注）
    context_parts = []
    sources = []
    for i, (chunk, score) in enumerate(results):
        context_parts.append(f"[{i+1}] {chunk}")
        sources.append((i+1, chunk[:30] + "…", score))

    context = "\n".join(context_parts)

    # 【修改】history 的 q 用改写后的版本，保证 LLM 理解上下文
    history_text = ""
    if history:
        history_text = "对话历史：\n" + "\n".join(
            f"用户：{h['q']}\n助手：{h['a']}" for h in history[-3:]
        ) + "\n\n"

    prompt = f"""{history_text}基于以下参考文档回答问题。如果文档中没有相关信息，请直接说"不知道"。回答时引用来源编号，例如"根据[1]，LoRA是..."。

参考文档：
{context}

问题：{rewritten_q}

回答："""

    resp = client.chat.completions.create(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    answer = resp.choices[0].message.content

    print(f"\n检索到的文档（共 {len(results)} 条）:")
    for idx, snippet, score in sources:
        print(f"  [{idx}] (相似度={score:.3f}) {snippet}")

    print(f"\n回答: {answer}")

    # 【修改】保存原始问题到历史（不是改写后的），方便用户看
    history.append({"q": original_q, "a": answer})
