import os
import json
import math
from datetime import datetime
from openai import OpenAI, APIError

# ====================================
# 1. 基本配置
# ====================================

MODEL = "deepseek-flash"

MAX_STEPS = 10
MAX_TOOL_CALLS = 24
MAX_OUTPUT_TOKENS = 2048

SYSTEM_PROMPT = """
你是一个能够使用工具完成任务的助手。

根据用户的任务，自主选择合适的工具。
需要计算时，请使用计算工具。
根据工具返回的结果决定下一步操作。
如果工具执行失败，可以修正参数后重试。
股票价格是模拟数据，不是真实行情。
任务完成后，直接给出最终回答。
无法完成时，如实说明原因。
不要编造工具执行结果。
"""

# ====================================
# 2. 本地工具函数
# ====================================

def calculate_mean(numbers):
    if not isinstance(numbers, list) or not numbers:
        raise ValueError("numbers 必须是非空列表")

    if any(
        type(x) not in (int, float) or not math.isfinite(x)
        for x in numbers
    ):
        raise ValueError("元素必须是有限数字")

    result = math.fsum(numbers) / len(numbers)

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
        raise ValueError("仅支持 AAPL 和 MSFT")

    return data[symbol]


def calculate_return(start_price, end_price):
    for price in [start_price, end_price]:
        if type(price) not in (int, float) or not math.isfinite(price):
            raise ValueError("价格必须是有限数字")

    if start_price <= 0 or end_price < 0:
        raise ValueError("价格不合法")

    result = end_price / start_price - 1

    if not math.isfinite(result):
        raise ValueError("计算结果超出数值范围")

    return result


def calculate_max_drawdown(prices):
    if not isinstance(prices, list) or not prices:
        raise ValueError("prices 必须是非空列表")

    if any(
        type(p) not in (int, float) or not math.isfinite(p) or p <= 0
        for p in prices
    ):
        raise ValueError("价格必须是大于 0 的有限数字")

    peak = prices[0]
    max_drawdown = 0.0

    for price in prices:
        if price > peak:
            peak = price
        drawdown = 1.0 - price / peak
        if drawdown > max_drawdown:
            max_drawdown = drawdown

    return max_drawdown


def get_datetime():
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ====================================
# 3. 工具注册表与工具描述
# ====================================

functions = {
    "calculate_mean": calculate_mean,
    "get_prices": get_prices,
    "calculate_return": calculate_return,
    "calculate_max_drawdown": calculate_max_drawdown,
    "get_datetime": get_datetime,
}


def define_tool(name, description, properties):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties.keys()),
            "additionalProperties": False,
        },
    }


tools = [
    define_tool(
        "calculate_mean",
        "计算数字列表的算术平均值。",
        {
            "numbers": {
                "type": "array",
                "items": {"type": "number"},
            }
        },
    ),
    define_tool(
        "get_prices",
        "获取 AAPL 或 MSFT 的模拟历史股价。",
        {
            "symbol": {"type": "string"}
        },
    ),
    define_tool(
        "calculate_return",
        "根据起始价格和结束价格计算简单收益率，以小数返回。",
        {
            "start_price": {"type": "number"},
            "end_price": {"type": "number"},
        },
    ),
    define_tool(
        "calculate_max_drawdown",
        "计算价格序列的最大回撤，以非负小数返回。",
        {
            "prices": {
                "type": "array",
                "items": {"type": "number"},
            }
        },
    ),
    define_tool(
        "get_datetime",
        "获取本地电脑当前日期、时间和时区。",
        {},
    ),
]

# ====================================
# 4. 工具执行器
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
# 5. 大模型调用
# ====================================

def call_llm(context, client):
    return client.responses.create(
        model=MODEL,
        input=context,
        tools=tools,
        tool_choice="auto",
        reasoning={"effort": "none"},
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )


# ====================================
# 6. Agent Loop
# ====================================

def run_agent(
    messages,
    user_input,
    call_model,
    max_steps=MAX_STEPS,
    max_tool_calls=MAX_TOOL_CALLS,
):
    context = messages + [
        {
            "role": "user",
            "content": user_input,
        }
    ]

    tool_count = 0

    for step in range(1, max_steps + 1):
        print(f"\n[Step {step}] Calling LLM...")

        response = call_model(context)

        if response.status != "completed":
            raise RuntimeError(f"模型响应未完成：{response.status}")

        context.extend(
            item.model_dump(mode="json", exclude_none=True)
            for item in response.output
        )

        calls = [
            item
            for item in response.output
            if item.type == "function_call"
        ]

        if not calls:
            answer = response.output_text
            if not answer:
                raise RuntimeError("模型未返回有效回答")
            return context, answer

        if step == max_steps:
            raise RuntimeError("达到模型调用次数上限")

        if tool_count + len(calls) > max_tool_calls:
            raise RuntimeError("达到工具执行次数上限")

        for call in calls:
            tool_count += 1
            print(f"[Tool {tool_count}] {call.name}")
            print("[Arguments]", call.arguments)

            result = execute_tool(call.name, call.arguments)
            print("[Result]", result)

            context.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
            })

    raise RuntimeError("Agent 未能完成任务")


# ====================================
# 7. 用户交互
# ====================================

def main():
    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
        timeout=60.0,
        max_retries=0,
    )

    def call_model(context):
        return call_llm(context, client)

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    print("Mini Agent v1.0 (with Max Drawdown)")
    print("Commands: /history /clear /exit")

    while True:
        try:
            user_input = input("\nUser: ").strip()

            if not user_input:
                continue

            if user_input == "/exit":
                break

            if user_input == "/history":
                print(json.dumps(messages, indent=4, ensure_ascii=False))
                continue

            if user_input == "/clear":
                messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                print("Conversation cleared.")
                continue

            if user_input.startswith("/"):
                print("Unknown command.")
                continue

            messages, answer = run_agent(messages, user_input, call_model)
            print("\nAssistant:", answer)

        except (APIError, RuntimeError) as error:
            print("Error:", error)

        except (KeyboardInterrupt, EOFError):
            print("\nAgent stopped.")
            break


if __name__ == "__main__":
    main()
