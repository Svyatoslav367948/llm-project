"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent import confirmation
from assistant.agent.tools import TOOL_SCHEMAS, WAREHOUSES
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep


def _numbers(text: str) -> set[str]:
    return {
        re.sub(r"\s", "", value)
        for value in re.findall(r"(?<![\w-])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?![\w-])", text)
    }


def _quantity_mentioned(question: str, qty: int) -> bool:
    """Принимает количество из вопроса, но не любое число, например цену."""
    if type(qty) is not int or qty <= 0:
        return False
    words = {
        1: r"один|одна|одно|одну",
        2: r"два|две|двух",
        3: r"три|трех|трёх",
        4: r"четыре|четырех|четырёх",
        5: r"пять|пяти",
        6: r"шесть|шести",
        7: r"семь|семи",
        8: r"восемь|восьми",
        9: r"девять|девяти",
        10: r"десять|десяти",
    }
    number = rf"(?:{qty}|{words[qty]})" if qty in words else str(qty)
    unit = r"(?:шт(?:ук(?:а|и)?)?\.?|детал(?:ь|и|ей)|единиц(?:а|ы)?|экземпляр(?:а|ов)?|комплект(?:а|ов)?)"
    after = rf"(?<![\w-]){number}(?![\w-])\s*(?:{unit}(?=\s|[.,!?;:]|$)|(?=[PР][- ]?\d{{4}}))"
    before = rf"(?:количеств\w*|закаж(?:и|ите)|заказать|заказ|оформ(?:и|ите))\s*[:=]?\s*{number}(?![\w-])"
    return bool(re.search(after, question, re.IGNORECASE) or re.search(before, question, re.IGNORECASE))


def _interrupted_answer(results: list[dict], unavailable: bool) -> str:
    """Возвращает только уже полученные результаты при исчерпании лимита."""
    known = []
    for result in results:
        discontinued = " (снята с производства)" if result.get("discontinued") is True else ""
        if isinstance(result.get("answer"), str):
            known.append(result["answer"])
        if "price_rub" in result:
            known.append(f"Деталь {result.get('part_id', '')}{discontinued}: цена {result['price_rub']} руб.")
        if "qty" in result and "warehouse" in result and "order_id" not in result:
            known.append(
                f"Деталь {result.get('part_id', '')}{discontinued}: "
                f"склад {result['warehouse']}, остаток {result['qty']} шт."
            )
        if result.get("order_id"):
            known.append(f"Заказ {result['order_id']} создан.")
    if unavailable:
        known.append("Данные ERP получить не удалось.")
    known.append("Работа прервана: достигнут лимит шагов.")
    return " ".join(known)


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
    if confirm:
        action = confirmation.claim(question)
        if action is None and not confirmation.exists(question):
            # Явное подтверждение полного заказа в самом вопросе совместимо с исходным контрактом.
            proposed = llm.chat([{"role": "user", "content": question}], tools=TOOL_SCHEMAS)
            if len(proposed.tool_calls) != 1 or proposed.tool_calls[0].name != "create_service_order":
                return AgentResult("Не удалось определить подтверждённый заказ.", refused=True)
            args = proposed.tool_calls[0].arguments
            if not isinstance(args, dict) or set(args) != {"part_id", "warehouse", "qty", "model"}:
                return AgentResult("Некорректные параметры заказа.", refused=True)
            part, model, warehouse, qty = (args["part_id"], args["model"], args["warehouse"], args["qty"])
            codes = set(find_codes(question))
            parts_in_question = {code for code in codes if code_type(code) == "Part"}
            models_in_question = {code for code in codes if code_type(code) == "Model"}
            warehouses_in_question = {name for name in WAREHOUSES if name.casefold() in question.casefold()}
            if (
                not isinstance(part, str)
                or not re.fullmatch(r"P-\d{4}[A-Z]?", part, flags=re.ASCII)
                or normalize_code(part) not in codes
                or not isinstance(model, str)
                or normalize_code(model) not in codes
                or code_type(normalize_code(model)) != "Model"
                or not isinstance(warehouse, str)
                or warehouse not in WAREHOUSES
                or warehouse.casefold() not in question.casefold()
                or parts_in_question != {normalize_code(part)}
                or models_in_question != {normalize_code(model)}
                or warehouses_in_question != {warehouse}
                or not _quantity_mentioned(question, qty)
            ):
                return AgentResult("Параметры заказа не подтверждены в вопросе.", refused=True)
            if confirmation.prepare(question, {"tool": "create_service_order", "args": args}):
                action = confirmation.claim(question)
        if action is None:
            return AgentResult("Нет ожидающего подтверждения заказа для этого вопроса.", refused=True)
        args = action["args"]
        step = ToolStep("create_service_order", args)
        try:
            outcome = tools["create_service_order"](**args)
        except ErpUnavailable:
            step.error = "Результат заказа неизвестен: проверьте ERP перед повторной попыткой."
            return AgentResult(step.error, steps=[step], refused=True)
        step.result = outcome
        step.error = outcome.get("error")
        confirmation.complete(question)
        if step.error:
            return AgentResult(step.error, steps=[step], refused=True)
        return AgentResult(f"Заказ {outcome['order_id']} создан.", steps=[step])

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
                return AgentResult(_interrupted_answer(results, unavailable), steps=steps, sources=sorted(sources))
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
                if not _quantity_mentioned(question, qty):
                    step.error = "Количество не указано в вопросе."
                    return AgentResult("Укажите, сколько штук заказать.", steps=steps, sources=sorted(sources))
                if not confirm:
                    if (
                        set(args) != {"part_id", "warehouse", "qty", "model"}
                        or not isinstance(args.get("warehouse"), str)
                        or args["warehouse"] not in WAREHOUSES
                        or not isinstance(args.get("model"), str)
                        or not normalize_code(args["model"])
                        or code_type(normalize_code(args["model"])) != "Model"
                        or not re.fullmatch(r"P-\d{4}[A-Z]?", args.get("part_id", ""), flags=re.ASCII)
                        or qty <= 0
                    ):
                        step.error = "Некорректные параметры заказа."
                        messages.append(tool_message(call, {"error": step.error}))
                        continue
                    action = {"tool": call.name, "args": args}
                    if not confirmation.prepare(question, action):
                        return AgentResult(
                            "Для этого вопроса уже существует другой или обработанный заказ.", steps=steps, refused=True
                        )
                    # Ожидающее подтверждения действие ещё не вызвано в ERP.
                    steps.pop()
                    return AgentResult(
                        f"Подтвердите заказ: деталь {args['part_id']}, модель {args['model']}, "
                        f"склад {args['warehouse']}, количество {qty} шт.",
                        steps=steps,
                        sources=sorted(sources),
                        needs_confirmation=True,
                        pending_action=action,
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
            # Полные результаты сохраняются для проверки фактов; модели достаточно ответа поиска.
            shown = {key: value for key, value in outcome.items() if key != "facts"}
            messages.append(tool_message(call, shown))
