"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.
WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _schema(
        "search_knowledge",
        "Найти конкретные факты в графе знаний.",
        {"question": {"type": "string", "description": "Вопрос для поиска"}},
        ["question"],
    ),
    _schema(
        "summarize_topic",
        "Ответить на обзорный вопрос по сводкам сообществ.",
        {"question": {"type": "string", "description": "Обзорный вопрос"}},
        ["question"],
    ),
    _schema(
        "check_stock",
        "Проверить остаток детали на складе.",
        {
            "part_id": {"type": "string", "description": "Номер детали"},
            "warehouse": {"type": "string", "enum": WAREHOUSES},
        },
        ["part_id", "warehouse"],
    ),
    _schema(
        "get_price",
        "Получить цену детали.",
        {"part_id": {"type": "string", "description": "Номер детали"}},
        ["part_id"],
    ),
    _schema(
        "create_service_order",
        "Создать заказ детали после подтверждения пользователя.",
        {
            "part_id": {"type": "string", "description": "Номер детали"},
            "warehouse": {"type": "string", "enum": WAREHOUSES},
            "qty": {"type": "integer", "minimum": 1},
            "model": {"type": "string", "description": "Модель оборудования"},
        },
        ["part_id", "warehouse", "qty", "model"],
    ),
]


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    # TODO: пять функций поверх local_search, global_search и клиента ERP
    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Укажите вопрос."}
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Укажите вопрос."}
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def valid_part(part_id: str) -> bool:
        return isinstance(part_id, str) and re.fullmatch(r"P-\d{4}[A-Z]?", part_id, flags=re.ASCII) is not None

    def call_erp(method: Callable, *args) -> dict:
        try:
            return method(*args)
        except ErpNotFound as exc:
            return {"error": f"Данные ERP не найдены: {exc}"}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос: {exc}"}

    def check_stock(part_id: str, warehouse: str) -> dict:
        if not valid_part(part_id):
            return {"error": "Некорректный номер детали."}
        if warehouse not in WAREHOUSES:
            return {"error": "Неизвестный склад."}
        return call_erp(erp.get_stock, part_id, warehouse)

    def get_price(part_id: str) -> dict:
        if not valid_part(part_id):
            return {"error": "Некорректный номер детали."}
        return call_erp(erp.get_price, part_id)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        if not valid_part(part_id):
            return {"error": "Некорректный номер детали."}
        if warehouse not in WAREHOUSES:
            return {"error": "Неизвестный склад."}
        if type(qty) is not int or qty <= 0:
            return {"error": "Количество должно быть положительным целым числом."}
        if not isinstance(model, str) or not model.strip():
            return {"error": "Укажите модель оборудования."}
        return call_erp(erp.create_order, part_id, warehouse, qty, model)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
