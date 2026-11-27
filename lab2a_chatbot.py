import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    timeout=60.0
)

messages = [
    {
        "role": "system",
        "content": "你是一位乐于助人的助手。"
    }
]

while True:
    # 1. 接收用户输入（.strip() 去掉首尾空格）
    user_input = input("User: ").strip()

    if user_input == "/exit":
        break

    if not user_input:
        continue

    # 2. 把用户消息追加进历史列表
    messages.append({
        "role": "user",
        "content": user_input
    })

    # 3. 把完整历史列表传给大模型
    response = client.responses.create(
        model="deepseek-flash",
        input=messages,
        reasoning={"effort": "none"},
        max_output_tokens=2048
    )

    # 4. 提取回答，并追加进历史列表
    answer = response.output_text
    messages.append({
        "role": "assistant",
        "content": answer
    })

    # 5. 打印回答
    print("Assistant:", answer)
    print("\n--- 当前上下文 messages ---")
    print(json.dumps(messages, indent=4, ensure_ascii=False))