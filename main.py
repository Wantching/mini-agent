import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    timeout=60.0,
    max_retries=0
)

response = client.responses.create(
    model="deepseek-flash",
    input="请用一句话介绍你自己。",
    max_output_tokens=256
)

print(response.output_text)