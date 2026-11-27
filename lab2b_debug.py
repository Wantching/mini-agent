import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    timeout=60.0,
)

messages = [
    {"role": "system", "content": "你是一位乐于助人的助手。"}
]

while True:
    user_input = input("User: ").strip()

    if user_input == "/exit":
        break
    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})

    response = client.responses.create(
        model="deepseek-flash",
        input=messages,
        reasoning={"effort": "none"},
        max_output_tokens=2048,
    )

    answer = response.output_text
    messages.append({"role": "assistant", "content": answer})

    print("Assistant:", answer)
    print("\n--- 当前上下文 messages ---")
    print(json.dumps(messages, indent=4, ensure_ascii=False))