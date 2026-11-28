import json
from types import SimpleNamespace

from lab4b_agent import run_agent


def make_item(data):
    return SimpleNamespace(
        **data,
        model_dump=lambda **kwargs: data.copy(),
    )


def make_call(name, arguments, call_id):
    return SimpleNamespace(
        status="completed",
        output_text="",
        output=[
            make_item({
                "type": "function_call",
                "name": name,
                "arguments": json.dumps(arguments),
                "call_id": call_id,
            })
        ],
    )


def make_answer(text):
    return SimpleNamespace(
        status="completed",
        output_text=text,
        output=[
            make_item({
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                    }
                ],
            })
        ],
    )


def test_agent_loop():
    responses = iter([
        make_call("get_prices", {"symbol": "AAPL"}, "call_001"),
        make_call("calculate_mean", {"numbers": [100, 102, 105, 103, 110]}, "call_002"),
        make_answer("平均价格为 104。"),
    ])

    received_contexts = []

    def mock_llm(context):
        received_contexts.append(context.copy())
        return next(responses)

    context, answer = run_agent([], "获取 AAPL 价格并计算平均值", mock_llm)

    outputs = [
        item for item in context
        if item.get("type") == "function_call_output"
    ]

    assert len(received_contexts) == 3
    assert len(outputs) == 2

    first_result = json.loads(outputs[0]["output"])
    assert first_result["result"] == [100, 102, 105, 103, 110]

    second_result = json.loads(outputs[1]["output"])
    assert second_result["result"] == 104.0

    assert outputs[0]["call_id"] == "call_001"
    assert outputs[1]["call_id"] == "call_002"
    assert received_contexts[1][-1] == outputs[0]
    assert received_contexts[2][-1] == outputs[1]
    assert answer == "平均价格为 104。"

    print("Test passed: Agent Loop")


def test_max_steps():
    count = 0

    def mock_llm(context):
        nonlocal count
        count += 1
        return make_call("get_prices", {"symbol": "AAPL"}, f"call_{count}")

    try:
        run_agent([], "执行任务", mock_llm, max_steps=3)
    except RuntimeError as error:
        assert "上限" in str(error)
        assert count == 3
        print("Test passed: Max Steps")
    else:
        raise AssertionError("Agent 应该在达到上限后终止")


if __name__ == "__main__":
    test_agent_loop()
    test_max_steps()
