import os
import json
from pathlib import Path
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    timeout=60.0,
)

# 1. 把对话存到当前项目下的 conversations/conversation.json（已经在 .gitignore 里忽略，不会误提交）
HISTORY_FILE = Path(__file__).resolve().parent / "conversations" / "conversation.json"
SYSTEM_PROMPT = "你是一位乐于助人的助手。"


def save_conversation(messages):
    # 如果 conversations 文件夹还不存在，自动创建
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(messages, file, indent=4, ensure_ascii=False)


def load_conversation():
    with open(HISTORY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


messages = [{"role": "system", "content": SYSTEM_PROMPT}]

print("Commands: /save  /load  /exit")

while True:
    user_input = input("User: ").strip()

    if user_input == "/exit":
        break
    if not user_input:
        continue

    if user_input == "/save":
        save_conversation(messages)
        print(f"[System] 已保存到 {HISTORY_FILE}")
        continue

    if user_input == "/load":
        try:
            messages = load_conversation()
            print(f"[System] 已加载历史对话（共 {len(messages)} 条消息）")
        except FileNotFoundError:
            print("[System] 还没有保存过对话，请先 /save。")
        except json.JSONDecodeError:
            print("[System] 历史文件损坏，无法解析。")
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