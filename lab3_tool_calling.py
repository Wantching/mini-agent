import os
import json
import math
from datetime import datetime
from openai import OpenAI, APIError

# ====================================
# 1. 基本配置
# ====================================

MODEL = "deepseek-flash"

SYSTEM_PROMPT = """
你是一位乐于助人的助手。
需要计算、获取股票模拟数据或本地时间时，
请使用相应的工具。

股票价格是教学模拟数据，不是真实行情。
不能编造工具执行结果。
如果当前工具结果不足以完成任务，请如实说明。
"""

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    timeout=60.0,
    max_retries=0,
)

# ====================================
# 2. 工具函数
# ====================================

def calculate_mean(numbers):
    if not isinstance(numbers, list) or not numbers:
        raise ValueError("numbers 必须是非空列表")

    if any(
        type(x) not in (int, float) or not math.isfinite(x)
        for x in numbers
    ):
        raise ValueError("元素必须是有限数字")

    result = sum(numbers) / len(numbers)

    if not math.isfinite(result):
        raise ValueError("计算结果超出数值范围")

    return result


def get_prices(symbol):
    data = {
        "AAPL": [100, 102, 105, 103, 110],
        "MSFT": [200, 205, 210, 208, 212],
    }

    if not isinstance(symbol, str):
        raise ValueError("股票代码必须是字符串")

    symbol = symbol.upper()

    if symbol not in data:
        raise ValueError("不支持该股票代码")

    return data[symbol]


def get_datetime():
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ====================================
# 3. 工具注册表
# ====================================

functions = {
    "calculate_mean": calculate_mean,
    "get_prices": get_prices,
    "get_datetime": get_datetime,
}

# ====================================
# 4. 工具描述
# ====================================

tools = [
    {
        "type": "function",
        "name": "calculate_mean",
        "description": "计算一组数字的算术平均值。",
        "parameters": {
            "type": "object",
            "properties": {
                "numbers": {
                    "type": "array",
                    "items": {"type": "number"},
                }
            },
            "required": ["numbers"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_prices",
        "description": "获取 AAPL 或 MSFT 的模拟历史价格。",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"}
            },
            "required": ["symbol"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_datetime",
        "description": "获取本地电脑当前日期、时间和时区。",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
]

# ====================================
# 5. 通用工具执行器
# ====================================

def execute_tool(name, arguments):
    try:
        if name not in functions:
            raise ValueError("未知工具：" + name)

        args = json.loads(arguments)

        if not isinstance(args, dict):
            raise ValueError("参数必须是 JSON 对象")

        result = functions[name](**args)

        return {
            "ok": True,
            "result": result,
        }

    except (ValueError, TypeError, OverflowError) as error:
        return {
            "ok": False,
            "error": str(error),
        }


# ====================================
# 6. 模型调用
# ====================================

def call_llm(messages, tool_choice="auto"):
    response = client.responses.create(
        model=MODEL,
        input=messages,
        tools=tools,
        tool_choice=tool_choice,
        reasoning={"effort": "none"},
        max_output_tokens=2048,
    )

    if response.status != "completed":
        raise RuntimeError(f"模型响应未完成：{response.status}")

    return response


# ====================================
# 7. 一轮工具调用交互
# ====================================

def run_turn(messages, user_input):
    context = messages + [
        {
            "role": "user",
            "content": user_input,
        }
    ]

    # 第一次调用模型
    response = call_llm(context)

    # 保存完整输出项
    context.extend(
        item.model_dump(mode="json", exclude_none=True)
        for item in response.output
    )

    # 提取工具调用
    calls = [
        item
        for item in response.output
        if item.type == "function_call"
    ]

    # 如果没有工具调用，直接返回
    if not calls:
        if not response.output_text:
            raise RuntimeError("模型未返回文本回答")
        return context, response.output_text

    # 限制单轮工具调用数量
    if len(calls) > 8:
        raise RuntimeError("工具调用数量超过上限")

    # 执行这一批工具
    for call in calls:
        print("\n[Tool Call]", call.name)
        print("[Arguments]", call.arguments)

        result = execute_tool(call.name, call.arguments)

        print("[Result]", result)

        # 保存工具执行结果
        context.append({
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": json.dumps(result, ensure_ascii=False),
        })

    # 第二次调用模型（本章不允许继续调用新工具）
    final_response = call_llm(context, tool_choice="none")

    if any(item.type == "function_call" for item in final_response.output):
        raise RuntimeError("本轮不允许继续调用工具")

    if not final_response.output_text:
        raise RuntimeError("模型未返回最终回答")

    context.extend(
        item.model_dump(mode="json", exclude_none=True)
        for item in final_response.output
    )

    return context, final_response.output_text


# ====================================
# 8. 主程序
# ====================================

def main():
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    print("Mini Chatbot with Tools")
    print("Commands: /history /clear /exit")

    while True:
        user_input = input("\nUser: ").strip()

        if not user_input:
            continue

        if user_input == "/exit":
            break

        if user_input == "/history":
            print(json.dumps(messages, indent=4, ensure_ascii=False))
            continue

        if user_input == "/clear":
            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                }
            ]
            print("Conversation cleared.")
            continue

        try:
            messages, answer = run_turn(messages, user_input)
            print("\nAssistant:", answer)
        except (APIError, RuntimeError) as error:
            print("Error:", error)


if __name__ == "__main__":
    main()