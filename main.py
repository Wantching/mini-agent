import os
import json
from pathlib import Path
from openai import OpenAI, APIError

# ==============================
# 1. 基本配置
# ==============================

MODEL = "deepseek-flash"

SYSTEM_PROMPT = "你是一位乐于助人的助手，回答清晰准确。"

HISTORY_FILE = (
    Path(__file__).resolve().parent
    / "conversations"
    / "conversation.json"
)

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    timeout=60.0,
    max_retries=0,
)


# ==============================
# 2. 上下文管理
# ==============================

def build_context(messages, max_turns=1):
    system = messages[:1]
    recent = messages[1:][-(max_turns * 2 + 1):]
    return system + recent

def create_context():
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]


def show_context(messages):
    print(json.dumps(messages, indent=4, ensure_ascii=False))


# ==============================
# 3. 模型调用
# ==============================

def call_llm(messages):
    return client.responses.create(
        model=MODEL,
        input=messages,
        reasoning={"effort": "none"},
        max_output_tokens=2048,
    )


# ==============================
# 4. 保存和加载对话
# ==============================

def save_conversation(messages):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(messages, file, indent=4, ensure_ascii=False)


def load_conversation():
    with open(HISTORY_FILE, "r", encoding="utf-8") as file:
        messages = json.load(file)

    if not isinstance(messages, list) or not messages:
        raise ValueError("无效的历史消息列表")

    for i, message in enumerate(messages):
        expected_role = (
            "system" if i == 0
            else "user" if i % 2 == 1
            else "assistant"
        )
        if (
            not isinstance(message, dict)
            or message.get("role") != expected_role
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError("无效的消息格式")

    if len(messages) % 2 == 0:
        raise ValueError("历史对话不完整")

    return messages


# ==============================
# 5. 主程序
# ==============================

def main():
    messages = create_context()
    total_input_tokens = 0
    total_output_tokens = 0

    print("Mini Chatbot")
    print("Commands: /history /clear /save /load /usage /exit")

    while True:
        user_input = input("\nUser: ").strip()

        if not user_input:
            continue

        # ---- 处理本地命令 ----
        if user_input == "/exit":
            print("Goodbye!")
            break

        if user_input == "/history":
            show_context(messages)
            continue

        if user_input == "/clear":
            messages = create_context()
            print("Conversation cleared.")
            continue

        if user_input == "/save":
            try:
                save_conversation(messages)
                print("Conversation saved.")
            except OSError as error:
                print("Save failed:", error)
            continue

        if user_input == "/load":
            try:
                messages = load_conversation()
                print("Conversation loaded.")
            except (OSError, ValueError) as error:
                print("Load failed:", error)
            continue

        if user_input == "/usage":
            print("Input Tokens:", total_input_tokens)
            print("Output Tokens:", total_output_tokens)
            print("Total Tokens:", total_input_tokens + total_output_tokens)
            continue

        if user_input.startswith("/"):
            print("Unknown command.")
            continue

        # ---- 构造本轮待发送上下文（避免请求失败污染原记录）----
        pending_messages = messages + [
            {
                "role": "user",
                "content": user_input,
            }
        ]

        # ---- 调用大模型 ----
        try:
            context = build_context(pending_messages, max_turns=1)
            response = call_llm(context)
        except APIError as error:
            print("API Error:", error)
            continue

        # ---- 统计 Token ----
        if response.usage is not None:
            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens

        # ---- 检查响应完整性 ----
        answer = response.output_text
        if response.status != "completed" or not answer:
            print("Incomplete response:", response.status)
            continue

        # ---- 确认成功后再更新正式上下文 ----
        pending_messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
        messages = pending_messages

        print("Assistant:", answer)


if __name__ == "__main__":
    main()