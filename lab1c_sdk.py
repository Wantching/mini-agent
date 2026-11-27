import os
from openai import OpenAI

# 1. 初始化客户端
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

# 2. 调用 Responses API
response = client.responses.create(
    model="deepseek-flash",
    input="请用一句话解释什么是 AI Agent。",
    reasoning={"effort": "none"}
)

# 3. 打印快捷提取的回答
print("=== 快捷文本输出 (response.output_text) ===")
print(response.output_text)

# 4. 重点观察：SDK 返回的到底是个什么对象？
print("\n=== 对象类型 ===")
print(type(response))

# 5. 关键属性逐项探查（为以后做 Agent 准备）
print("\n=== 核心字段探测 ===")
print("响应 ID:", response.id)
print("响应状态:", response.status)
print("Token 用量:", response.usage)
print("原始输出项列表 (response.output):", response.output)