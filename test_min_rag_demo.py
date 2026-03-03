import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

def format_docs(docs):
    return "\n".join(doc.page_content for doc in docs)

# 1️⃣ 准备知识库（示例文档）
docs = [
    "巴黎是法国的首都，以其艺术、时尚和埃菲尔铁塔闻名。",
    "东京是日本的首都，人口超过1300万，是全球最大的都市之一。",
    "开罗位于埃及，靠近尼罗河，拥有古老的金字塔。",
]

# 2️⃣ 加载嵌入模型（用于向量化文档）
print("[INFO] 加载嵌入模型...")
embeddings = HuggingFaceEmbeddings(
    model_name="D:/PersonCoding/models/BAAI-bge-small-zh-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},)
print("[INFO] 嵌入模型加载完成")

# 3️⃣ 构建向量数据库（FAISS）
print("[INFO] 构建向量库...")
vector_store = FAISS.from_texts(docs, embeddings)
print("[INFO] 向量库构建完成")

# 4️⃣ 加载小型语言模型（例如：TinyLlama 或 Phi-2，这里用更轻量的）
# 注意：若内存不足，可改用更小模型如 'microsoft/phi-2'（需约5GB RAM）"Qwen/Qwen2.5-0.5B-Instruct"
model_name = "D:/PersonCoding/models/HuggingFace-SmolM2-135M"  # 超小模型，仅135M参数
tokenizer = AutoTokenizer.from_pretrained(model_name) # 分词器
model = AutoModelForCausalLM.from_pretrained(  # 语言模型
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

pipe = pipeline( # 文本生成管道
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=256,  # 增加生成长度
    do_sample=True,      # 启用采样
    temperature=0.3,     # 提高温度增加多样性
    pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.eos_token_id,
    return_full_text=False,  # 只返回生成的文本
)

llm = HuggingFacePipeline(pipeline=pipe) #LangChain LLM 接口
print("[INFO] 语言模型加载完成")

# 5️⃣ 构建 RAG 链
"""
# LangChain 的高层封装 API（属于 legacy 或经典接口）
# 默认使用内置的提示模板（不是你自定义的 template！），除非你通过 prompt 参数显式传入
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    # LangChain 中用于将向量数据库（如 FAISS、Chroma 等）转换为一个 检索器（Retriever）对象 的方法
    # 通过 search_kwargs 参数控制其检索行为: 每次查询时返回最相似的 1 个文档（因为 k=1）
    retriever=vector_store.as_retriever(search_kwargs={"k": 1}),
    # 表示将所有检索到的文档直接“塞进”提示词（适用于短上下文）
    chain_type="stuff"
    # 可以返回引用的原始文档（便于溯源）
    return_source_documents=True  
)
"""

# 定义提示模板
template = """基于以下上下文信息回答问题。如果无法从上下文中找到答案，请说明你不知道。
上下文：
{context}

问题：{question}
回答："""

prompt = PromptTemplate.from_template(template)

# 使用 LCEL（LangChain Expression Language） 构建： 现代 LangChain 推荐的方式（LCEL），更灵活、可组合、可调试
# 构建检索增强链：llm 对象会用于后续的问答链
retriever = vector_store.as_retriever(search_kwargs={"k": 1})
qa_chain = (
    # RunnablePassthrough() 是 LangChain 中一个非常实用的 “透传”组件（Runnable），属于 LCEL（LangChain Expression Language） 的一部分
    {"context": retriever | format_docs,  # 关键修改：将文档列表转为文本
     "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser() # 输出是纯字符串
)

# 6️⃣ 提问
question = "巴黎是哪个国家的首都？"
print(f"\n[问题] {question}")

result = qa_chain.invoke(question)
print(f"[答案] {result}")