from lab3_tool_calling import execute_tool

test_cases = [
    ("正常计算平均值", "calculate_mean", '{"numbers": [10, 20, 30]}'),
    ("正常查模拟股价", "get_prices", '{"symbol": "AAPL"}'),
    ("空列表报错", "calculate_mean", '{"numbers": []}'),
    ("非法元素类型报错", "calculate_mean", '{"numbers": ["abc"]}'),
    ("未知函数报错", "unknown_function", "{}"),
    ("非法 JSON 报错", "calculate_mean", "{not_json"),
    ("多余未定义参数报错", "get_prices", '{"symbol": "AAPL", "extra": 1}'),
]

for title, name, args in test_cases:
    print(f"=== {title} ===")
    print(execute_tool(name, args))
