# rag_minimal.py

import os, json, hashlib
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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
load_dotenv()

# 获取当前脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
VECTORDB_PATH = os.path.join(SCRIPT_DIR, "vectorstore")
CACHE_META_PATH = os.path.join(VECTORDB_PATH, "cache_meta.json")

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


def get_docs_hash(data_dir: str) -> str:
    """计算文档目录的哈希值，用于检测文档是否变更"""
    hasher = hashlib.md5()
    for fname in sorted(os.listdir(data_dir)):
        fpath = os.path.join(data_dir, fname)
        if os.path.isfile(fpath):
            with open(fpath, 'rb') as f:
                hasher.update(f.read())
    return hasher.hexdigest()

def build_rag():
    embeddings = HuggingFaceEmbeddings(
        model_name="D:/PersonCoding/models/BAAI-bge-small-zh-v1.5",  # 也可使用模型名称，自动下载
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, # 每个文本块最多包含 500 个字符
        chunk_overlap=100, # 当前文本块的最后 100 个字符，会作为下一个文本块的开头部分重复出现
        separators=["\n\n", "\n", "。", "！", "？", "，", " "],
    )

    # 检查是否需要重建向量库
    need_rebuild = True
    if os.path.exists(VECTORDB_PATH):
        current_hash = get_docs_hash(DATA_DIR)
        if os.path.exists(CACHE_META_PATH):
            with open(CACHE_META_PATH, 'r') as f:
                cache_meta = json.load(f)
            if cache_meta.get("docs_hash") == current_hash:
                need_rebuild = False
                print("[INFO] 文档未变更，加载已保存的向量库...")
                vectordb = FAISS.load_local(
                    VECTORDB_PATH,
                    embeddings,
                    allow_dangerous_deserialization=True
                )
    
    if need_rebuild:
        print("[INFO] 构建新的向量库...")
        docs = load_docs(DATA_DIR)
        chunks = splitter.split_documents(docs)
        vectordb = FAISS.from_documents(chunks, embeddings)
        
        # 保存向量库
        os.makedirs(VECTORDB_PATH, exist_ok=True)
        vectordb.save_local(VECTORDB_PATH)
        
        # 保存元数据
        with open(CACHE_META_PATH, 'w') as f:
            json.dump({"docs_hash": get_docs_hash(DATA_DIR)}, f)
        print(f"[INFO] 向量库已保存到：{VECTORDB_PATH}")
    
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})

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
