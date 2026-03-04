# rag_minimal.py

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv
load_dotenv()

# 删除这行
# from langchain_community.chains import RetrievalQA
# 新增这些导入
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 获取当前脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")


def load_docs(data_dir: str):
    """多格式文档加载：pdf / docx / md"""
    docs = []
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            continue

        if fname.lower().endswith(".pdf"):
            loader = PyPDFLoader(fpath)
        elif fname.lower().endswith(".docx"):
            loader = Docx2txtLoader(fpath)
        elif fname.lower().endswith(".md"):
            loader = UnstructuredMarkdownLoader(fpath)
        else:
            continue

        file_docs = loader.load()
        for d in file_docs:
            d.metadata["source"] = fname
        docs.extend(file_docs)

    return docs


def build_rag():
    # 1. 文档加载
    docs = load_docs(DATA_DIR)
    print(f"[INFO] 加载原始文档片段：{len(docs)}")

    # 2. 分块
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, # 每个文本块最多包含 500 个字符
        chunk_overlap=100, # 当前文本块的最后 100 个字符，会作为下一个文本块的开头部分重复出现
        separators=["\n\n", "\n", "。", "！", "？", "，", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"[INFO] 分块后总块数：{len(chunks)}")

    # 3. 向量化（使用镜像源自动下载）
    print("[INFO] 正在加载嵌入模型...")
    embeddings = HuggingFaceEmbeddings(
        model_name="D:/PersonCoding/models/BAAI-bge-small-zh-v1.5",  # 也可使用模型名称，自动下载
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print("[INFO] 嵌入模型加载完成")

    # 4. 构建向量库（FAISS）： chunks是文本列表
    vectordb = FAISS.from_documents(chunks, embeddings)
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    # 5. 构建问答链（使用 ChatOpenAI）
    llm = ChatOpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL"),
        model="qwen-plus",
        temperature=0,
    )

    # 定义提示模板
    template = """基于以下上下文信息回答问题。如果无法从上下文中找到答案，请说明你不知道。
    上下文：
    {context}

    问题：{question}
    回答："""
    
    prompt = ChatPromptTemplate.from_template(template)

    # 构建检索增强链
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, vectordb


def main():
    rag_chain, vectordb = build_rag()

    while True:
        query = input("\n请输入你的问题（q 退出）：").strip()
        if query.lower() in {"q", "quit", "exit"}:
            break

        result = rag_chain.invoke(query)
        print("\n[回答]")
        print(result)

        retriever = vectordb.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke(query)
        
        print("\n[参考片段]")
        for i, d in enumerate(docs, 1):
            print(f"--- 片段 {i}（来自 {d.metadata.get('source')}）---")
            print(d.page_content[:120].replace("\n", " ") + "...\n")


if __name__ == "__main__":
    main()
