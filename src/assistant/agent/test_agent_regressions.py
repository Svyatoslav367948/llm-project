"""Регрессионные проверки результатов и валидации заказа агентом."""

import pytest

from assistant.agent.agent import _quantity_mentioned, run_agent
from assistant.infra.llm import LLMResponse, ToolCall
from assistant.infra.testing import FakeLLM


def test_step_limit_preserves_already_received_price():
    calls = []

    def price(part_id):
        calls.append(part_id)
        return {"part_id": part_id, "price_rub": 2630, "discontinued": True}

    llm = FakeLLM(
        [
            LLMResponse("", [ToolCall("1", "get_price", {"part_id": "P-1042B"})]),
            LLMResponse("", [ToolCall("2", "get_price", {"part_id": "P-1042B"})]),
        ]
    )
    result = run_agent("Сколько стоит P-1042B?", llm, {"get_price": price}, max_steps=1)

    assert calls == ["P-1042B"]
    assert "2630" in result.answer and "прерван" in result.answer.lower()
    assert "снята с производства" in result.answer


def test_order_rejects_part_code_as_equipment_model():
    calls = []
    order = {"part_id": "P-1042B", "warehouse": "Казань", "qty": 2, "model": "P-1042B"}
    tools = {"create_service_order": lambda **args: calls.append(args)}
    llm = FakeLLM([LLMResponse("", [ToolCall("1", "create_service_order", order)]), "Модель указана неверно."])

    result = run_agent("Закажи 2 штуки P-1042B на склад Казань.", llm, tools)

    assert calls == []
    assert result.steps[0].error
    assert not result.needs_confirmation


@pytest.mark.parametrize("question", ["Закажи 2 штуки", "Количество: 2", "Нужно две детали", "Закажи 2 P-1042B"])
def test_order_quantity_accepts_explicit_forms(question):
    assert _quantity_mentioned(question, 2)


def test_price_in_question_is_not_treated_as_order_quantity():
    question = "Закажи P-1042B для AR-210 на склад Казань. Цена 2 рубля."
    order = {"part_id": "P-1042B", "warehouse": "Казань", "qty": 2, "model": "AR-210"}
    calls = []
    llm = FakeLLM([LLMResponse("", [ToolCall("1", "create_service_order", order)])])

    result = run_agent(question, llm, {"create_service_order": lambda **args: calls.append(args)})

    assert calls == [] and not result.needs_confirmation
    assert "сколько" in result.answer.lower()
