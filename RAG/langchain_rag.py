"""LangChain RAG —— 和你手写的 minimal_rag_v3 做对比"""
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA



# ═══ 1. 文档（和手写版一模一样）═══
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

# ═══ 2. 文本分块 ═══
# 手写版你用句号分，LangChain 用 RecursiveCharacterTextSplitter
# 区别：先按段落分 → 按句号 → 按空格 → 按字符，尽量不把句子切断
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,      # 每块最多 200 字符
    chunk_overlap=50,    # 相邻块重叠 50 字符（防止关键词被切在两块中间）
    separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
)
chunks = splitter.create_documents(documents)
print(f"文档被切成 {len(chunks)} 块")

# ═══ 3. 向量化（和手写版一样用 BGE）═══
# 手写版: SentenceTransformer("D:/.../bge-small-zh-v1.5").encode(...)
# LangChain 封装成 HuggingFaceEmbeddings，接口更统一
embeddings = HuggingFaceEmbeddings(
    model_name="D:/PycharmProjects/LLMle/models/BAAI/bge-small-zh-v1.5",
    model_kwargs={"device": "cuda"},
)

# ═══ 4. 建索引 ═══
# 手写版: index = faiss.IndexFlatIP(dim); index.add(...)
# LangChain 把 FAISS 包装成 from_documents 一行搞定
vectorstore = FAISS.from_documents(chunks, embeddings)

# ═══ 5. LLM ═══
# 手写版: client = OpenAI(base_url="...", api_key="...")
# LangChain 封装成 ChatOllama，自动处理 OpenAI 兼容
llm = ChatOllama(model="qwen2.5:7b", temperature=0)

# ═══ 6. Prompt 模板 ═══
# 手写版: f"""基于以下参考文档...{context}...问题：{query}"""
# LangChain 用 PromptTemplate，{context} 和 {question} 自动填充
prompt = PromptTemplate.from_template("""基于以下参考文档回答问题。如果文档中没有相关信息，请直接说"不知道"。回答时引用来源。

参考文档：
{context}

问题：{question}

回答：""")

# ═══ 7. 组装成链 ═══
# 手写版: retrieve() → 拼 prompt → client.create()，三个函数自己调
# LangChain: RetrievalQA，把检索+生成串成一条链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",          # "stuff"=把所有检索结果拼成一个 prompt（你手写版的做法）
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True,  # 返回引用文档
)

# ═══ 交互循环 ═══
print("LangChain RAG 已就绪（输入 quit 退出）\n")

while True:
    q = input("\n你的问题: ").strip()
    if q.lower() == "quit":
        break
    if not q:
        continue

    result = qa_chain.invoke({"query": q})

    print(f"回答: {result['result']}")
    print(f"\n引用来源:")
    for doc in result["source_documents"]:
        print(f"  · {doc.page_content[:60]}...")
