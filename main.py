import os
from openai import (
    OpenAI,
    APIError,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

# 1. 初始化客户端（只创建一次，后面重复使用）
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    timeout=60.0,
    max_retries=0,
)

MODEL = "deepseek-flash"


# 2. 定义函数：相当于把原来散在全局的代码“打包”起来
#    prompt: str 和 -> str 只是类型提示（方便人读，不影响运行）
def call_llm(prompt: str) -> str:
    # 边界检查：如果 prompt 是空字符串，或者全是空格（strip() 去掉首尾空格后为空）
    if not prompt or not prompt.strip():
        return "输入不能为空，请重新输入。"

    # try...except 相当于 C++ 里的 try...catch，防止联网失败时整个程序直接崩溃
    try:
        response = client.responses.create(
            model=MODEL,
            input=prompt,
            reasoning={"effort": "none"},
            max_output_tokens=256,
        )
        return response.output_text

    except AuthenticationError:
        return "错误：API Key 无效或已失效，请检查 DEEPSEEK_API_KEY。"
    except APITimeoutError:
        return "错误：请求超时，请检查网络后重试。"
    except RateLimitError:
        return "错误：请求频率过高或额度不足。"
    except APIConnectionError:
        return "错误：网络连接失败，无法连接到 DeepSeek 服务器。"
    except APIError as e:
        # 兜底捕获其他 API 错误（例如模型名写错会触发 BadRequestError/NotFoundError，它们都继承自 APIError）
        return f"错误：模型接口返回异常（{e}）。"


# 3. 程序入口：相当于 C++ 的 int main()
#    只有直接运行 python main.py 时才会执行这里；以后别的脚本 import main 时不会自动跑这里
if __name__ == "__main__":
    user_input = input("User: ")
    answer = call_llm(user_input)
    print("Assistant:", answer)