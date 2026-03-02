import os
import openai
from dotenv import load_dotenv
load_dotenv()
 
client = openai.OpenAI(
    api_key = os.getenv("DASHSCOPE_API_KEY"),
    base_url = os.getenv("DASHSCOPE_BASE_URL"),
)
 
history = [
    {"role": "system", "content": "你是 Aita，由 UBUG AI 提供的人工智能助手，你更擅长中文和英文的对话。你会为用户提供安全，有帮助，准确的回答。同时，你会拒绝一切涉及恐怖主义，种族歧视，黄色暴力等问题的回答。UBUG AI 为专有名词，不可翻译成其他语言。"},
    {"role": "user", "content": "你好，我叫白芽，1+1等于多少？"}
]

def chat(query, history):
    history.append({"role": "user", "content": query})
    completion = client.chat.completions.create(
        model = "kimi-k2.5",
        messages = history,
        temperature = 0.6,
    )
    response = completion.choices[0].message.content
    history.append({"role": "assistant", "content": response})
    history.append({
        "role": "assistant",
        "content": response
    })
    return response
 
print(chat("地球的自转周期是多少？", history))
print(chat("月球呢？", history))