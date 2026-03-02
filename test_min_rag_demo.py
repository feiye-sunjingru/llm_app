from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain.chains.question_answering import RetrievalQA
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

# 1️⃣ 准备知识库（示例文档）
docs = [
    "巴黎是法国的首都，以其艺术、时尚和埃菲尔铁塔闻名。",
    "东京是日本的首都，人口超过1300万，是全球最大的都市之一。",
    "开罗位于埃及，靠近尼罗河，拥有古老的金字塔。",
]

# 2️⃣ 加载嵌入模型（用于向量化文档）
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 3️⃣ 构建向量数据库（FAISS）
vector_store = FAISS.from_texts(docs, embeddings)

# 4️⃣ 加载小型语言模型（例如：TinyLlama 或 Phi-2，这里用更轻量的）
# 注意：若内存不足，可改用更小模型如 'microsoft/phi-2'（需约5GB RAM）
model_name = "HuggingFaceTB/SmolLM-135M"  # 超小模型，仅135M参数
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100,
    temperature=0.3,
    do_sample=False,
)

llm = HuggingFacePipeline(pipeline=pipe)

# 5️⃣ 构建 RAG 链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_store.as_retriever(search_kwargs={"k": 1}),
    chain_type="stuff",
    return_source_documents=True
)

# 6️⃣ 提问
question = "巴黎是哪个国家的首都？"
result = qa_chain.invoke({"query": question})

print("问题:", question)
print("答案:", result["result"])
print("参考文档:", result["source_documents"][0].page_content)