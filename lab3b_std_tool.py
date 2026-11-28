import math
import lab3_tool_calling
from lab3_tool_calling import calculate_mean, execute_tool


# 1. 定义新工具函数
def calculate_std(numbers):
    mean = calculate_mean(numbers)
    variance = sum((x - mean) ** 2 for x in numbers) / len(numbers)
    result = math.sqrt(variance)

    if not math.isfinite(result):
        raise ValueError("计算结果超出数值范围")

    return result


# 2. 注册进工具表 & 添加 JSON Schema 描述（不改动核心调度逻辑）
lab3_tool_calling.functions["calculate_std"] = calculate_std
lab3_tool_calling.tools.append(
    {
        "type": "function",
        "name": "calculate_std",
        "description": "计算一组数字的总体标准差。",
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
    }
)

if __name__ == "__main__":
    # 先跑 3 组标准差离线自测，再启动交互式对话（可用于 Lab 3C 真机测试）
    for data in ([1, 2, 3], [5, 5, 5], [10, 20, 30]):
        print(f"std{data} ->", execute_tool("calculate_std", f'{{"numbers": {data}}}'))
    print("-" * 40)
    lab3_tool_calling.main()
