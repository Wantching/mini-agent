import os
import json
import urllib.request

# 1. 从环境变量获取 API Key
api_key = os.environ["DEEPSEEK_API_KEY"]

# 2. 指定 API 接口地址
url = "https://api.deepseek.com/responses"

# 3. 构造请求体 (Python 字典)
data = {
    "model": "deepseek-flash",
    "input": "请用一句话解释什么是 AI Agent。",
    "reasoning": {"effort": "none"}
}

# 4. 构造请求头
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

# 5. 创建 HTTP 请求对象 (经历序列化与编码：dict -> json str -> bytes)
request = urllib.request.Request(
    url=url,
    data=json.dumps(data).encode("utf-8"),
    headers=headers,
    method="POST"
)

# 6. 发送网络请求并读取返回的原始字节流
print("正在发送 HTTP POST 请求到 DeepSeek 服务器...")
with urllib.request.urlopen(request, timeout=60) as response:
    raw_data = response.read()

# 7. 反序列化 (bytes -> dict)
result = json.loads(raw_data)

# 8. 安全提取模型生成的文本内容
texts = []
for item in result.get("output", []):
    if item.get("type") == "message":
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                texts.append(content.get("text", ""))

answer = "".join(texts)

# 9. 打印结果
print("\n--- 提取的模型回答 ---")
print(answer)

print("\n--- Token 用量统计 ---")
print(result.get("usage"))