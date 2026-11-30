"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep


def _numbers(text: str) -> set[str]:
    return {
        re.sub(r"\s", "", value)
        for value in re.findall(r"(?<![\w-])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?![\w-])", text)
    }


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    # TODO: цикл, проверки аргументов, повторы, подтверждение, проверка итогового ответа
    messages = [
        {"role": "system", "content": "Отвечай по результатам инструментов; не придумывай коды, цены и остатки."},
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    sources: set[str] = set()
    results: list[dict] = []
    cache: dict[str, dict] = {}
    unavailable = False
    refused = False
    corrections = 0
    while True:
        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        messages.append(response.as_message())
        if not response.tool_calls:
            evidence = question + " " + json.dumps(results, ensure_ascii=False)
            invalid_codes = set(find_codes(response.content)) - set(find_codes(evidence))
            invalid_numbers = _numbers(response.content) - _numbers(evidence)
            if invalid_codes or invalid_numbers:
                if corrections:
                    return AgentResult("В базе знаний не найдено.", steps=steps, sources=sorted(sources), refused=True)
                corrections += 1
                messages.append(
                    {"role": "user", "content": "Исправь ответ: используй только подтверждённые коды и числа."}
                )
                continue
            answer = response.content
            if unavailable and "ERP" not in answer.upper():
                answer += " Данные ERP получить не удалось."
            if len(steps) >= max_steps:
                answer += " Работа прервана: достигнут лимит шагов."
            return AgentResult(
                answer,
                steps=steps,
                sources=sorted(sources),
                refused=refused or "в базе знаний не найдено" in answer.lower(),
            )

        for call in response.tool_calls:
            if len(steps) >= max_steps:
                return AgentResult("Работа прервана: достигнут лимит шагов.", steps=steps, sources=sorted(sources))
            args = call.arguments if isinstance(call.arguments, dict) else {"_raw": str(call.arguments)}
            step = ToolStep(call.name, args)
            steps.append(step)
            error = None
            if call.name not in tools:
                error = "Неизвестный инструмент."
            elif "_raw" in args:
                error = "Не удалось прочитать аргументы."
            elif "part_id" in args and (
                not isinstance(args["part_id"], str)
                or normalize_code(args["part_id"])
                not in find_codes(question + " " + json.dumps(results, ensure_ascii=False))
            ):
                error = "Номер детали не подтверждён; сначала вызовите search_knowledge."
            if error is None and call.name == "create_service_order":
                qty = args.get("qty")
                if type(qty) is not int or str(qty) not in _numbers(question):
                    step.error = "Количество не указано в вопросе."
                    return AgentResult("Укажите, сколько штук заказать.", steps=steps, sources=sorted(sources))
                if not confirm:
                    return AgentResult(
                        "Требуется подтверждение заказа.",
                        steps=steps,
                        sources=sorted(sources),
                        needs_confirmation=True,
                        pending_action={"tool": call.name, "args": args},
                    )
            if error:
                step.error = error
                outcome = {"error": error}
            else:
                key = json.dumps([call.name, args], ensure_ascii=False, sort_keys=True)
                if key in cache:
                    outcome = cache[key]
                else:
                    for attempt in range(3):
                        try:
                            outcome = tools[call.name](**args)
                            break
                        except ErpUnavailable:
                            if attempt == 2:
                                unavailable = True
                                outcome = {"error": "Данные ERP получить не удалось."}
                        except TypeError:
                            outcome = {"error": "Некорректные аргументы инструмента."}
                            break
                    cache[key] = outcome
                step.result = outcome
                step.error = outcome.get("error")
                if step.error is None:
                    results.append(outcome)
                    sources.update(outcome.get("sources", []))
                    refused = refused or outcome.get("refused", False)
            messages.append(tool_message(call, outcome))
