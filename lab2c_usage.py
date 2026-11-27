import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    timeout=60.0,
)

messages = [
    {"role": "system", "content": "你是一位乐于助人的助手。"}
]

total_input_tokens = 0
total_output_tokens = 0

while True:
    user_input = input("User: ").strip()

    if user_input == "/exit":
        break
    if not user_input:
        continue

    if user_input == "/usage":
        total = total_input_tokens + total_output_tokens
        print(
            f"[Usage] Total Input: {total_input_tokens} | "
            f"Total Output: {total_output_tokens} | Total: {total}"
        )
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

    if response.usage is not None:
        in_tokens = response.usage.input_tokens
        out_tokens = response.usage.output_tokens
        total_input_tokens += in_tokens
        total_output_tokens += out_tokens
        print(f"[Usage] Input: {in_tokens} | Output: {out_tokens}")