
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
load_dotenv()

def get_session_history(session_id: str):
    if session_id not in store:
        # 存储单个会话的历史（内存版，生产可用 Redis/PostgreSQL 等）
        # 若需持久化（如 Web 应用），可替换为：RedisChatMessageHistory 或 PostgresChatMessageHistory
        store[session_id] = ChatMessageHistory()
    return store[session_id]


# 1. 创建 LLM 和 Prompt（LCEL 风格）
llm = ChatOpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    model="qwen-plus",
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个有记忆的助手。请根据之前的对话历史回答用户问题。"),
    # 在 prompt 中预留位置插入历史消息
    MessagesPlaceholder(variable_name="history"),  
    ("human", "{input}")
])

# 2. 构建基础链（纯 LCEL）
chain = prompt | llm

# 3. 创建一个存储会话历史的字典（模拟多会话）
store = {}

# 4. 包装成带记忆的可运行对象
with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# 5. 调用（指定 session_id 以区分不同用户/会话）
response1 = with_history.invoke(
    {"input": "我叫小明"},
    config={"configurable": {"session_id": "user_123"}}
)
print(response1.content)

response2 = with_history.invoke(
    {"input": "我叫什么名字？"},
    config={"configurable": {"session_id": "user_123"}}
)
print(response2.content)  # 应该能正确回答“小明”