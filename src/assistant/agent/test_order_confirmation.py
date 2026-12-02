"""Регрессионные проверки подтверждения заказов."""

from assistant.agent.agent import run_agent
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.llm import LLMResponse, ToolCall
from assistant.infra.testing import FakeLLM

QUESTION = "Закажи 2 штуки P-1042B для AR-210 на склад Казань."
ORDER = {"part_id": "P-1042B", "warehouse": "Казань", "qty": 2, "model": "AR-210"}


def test_confirm_executes_saved_order_once(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    calls = []
    tools = {"create_service_order": lambda **args: calls.append(args) or {"order_id": "SO-000001"}}
    proposed = LLMResponse("", [ToolCall("1", "create_service_order", ORDER)])
    result = run_agent(QUESTION, FakeLLM([proposed]), tools)
    assert result.needs_confirmation and calls == []
    assert all(str(ORDER[key]) in result.answer for key in ("part_id", "model", "warehouse", "qty"))
    assert not any(step.tool == "create_service_order" and step.error is None for step in result.steps)
    result = run_agent(QUESTION, FakeLLM([]), tools, confirm=True)
    assert "SO-000001" in result.answer and calls == [ORDER]
    result = run_agent(QUESTION, FakeLLM([]), tools, confirm=True)
    assert result.refused and calls == [ORDER]

    second = run_agent(QUESTION, FakeLLM([proposed]), tools)
    assert second.needs_confirmation and calls == [ORDER]
    result = run_agent(QUESTION, FakeLLM([]), tools, confirm=True)
    assert "SO-000001" in result.answer and calls == [ORDER, ORDER]


def test_unknown_outcome_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    calls = []

    def unavailable(**args):
        calls.append(args)
        raise ErpUnavailable("timeout")

    tools = {"create_service_order": unavailable}
    proposed = LLMResponse("", [ToolCall("1", "create_service_order", ORDER)])
    run_agent(QUESTION, FakeLLM([proposed]), tools)
    result = run_agent(QUESTION, FakeLLM([]), tools, confirm=True)
    assert result.refused and "проверьте ERP" in result.answer
    assert run_agent(QUESTION, FakeLLM([]), tools, confirm=True).refused
    assert calls == [ORDER]
    assert run_agent(QUESTION, FakeLLM([proposed]), tools).refused


def test_pending_order_is_not_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    calls = []
    tools = {"create_service_order": lambda **args: calls.append(args) or {"order_id": "SO-000001"}}
    first = LLMResponse("", [ToolCall("1", "create_service_order", ORDER)])
    second = LLMResponse("", [ToolCall("2", "create_service_order", {**ORDER, "warehouse": "Москва"})])
    assert run_agent(QUESTION, FakeLLM([first]), tools).needs_confirmation
    assert run_agent(QUESTION, FakeLLM([second]), tools).refused
    run_agent(QUESTION, FakeLLM([]), tools, confirm=True)
    assert calls == [ORDER]


def test_immediate_confirmation_requires_all_order_parameters(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    calls = []
    tools = {"create_service_order": lambda **args: calls.append(args) or {"order_id": "SO-000001"}}
    proposed = LLMResponse("", [ToolCall("1", "create_service_order", ORDER)])
    result = run_agent(QUESTION, FakeLLM([proposed]), tools, confirm=True)
    assert "SO-000001" in result.answer and calls == [ORDER]

    changed = {**ORDER, "warehouse": "Москва"}
    proposed = LLMResponse("", [ToolCall("2", "create_service_order", changed)])
    result = run_agent(QUESTION + " срочно", FakeLLM([proposed]), tools, confirm=True)
    assert result.refused and calls == [ORDER]


def test_immediate_confirmation_rejects_multiple_part_candidates(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    calls = []
    tools = {"create_service_order": lambda **args: calls.append(args) or {"order_id": "SO-000001"}}
    proposed = LLMResponse("", [ToolCall("1", "create_service_order", ORDER)])
    question = "Закажи 2 штуки P-1042 или P-1042B для AR-210 на склад Казань."

    result = run_agent(question, FakeLLM([proposed]), tools, confirm=True)

    assert result.refused and not calls
