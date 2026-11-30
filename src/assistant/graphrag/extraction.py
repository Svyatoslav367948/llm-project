"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)


def _parse_response(content: str) -> dict:
    """Проверяет структуру ответа до обработки его содержимого."""
    data = json.loads(content)
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("entities"), list)
        or not isinstance(data.get("relations"), list)
    ):
        raise ValueError("Ожидаются списки entities и relations")
    for item in data["entities"]:
        if not isinstance(item, dict) or item.get("type") not in ENTITY_TYPES or not isinstance(item.get("name"), str):
            raise ValueError("Некорректная сущность")
    for item in data["relations"]:
        if (
            not isinstance(item, dict)
            or item.get("subject_type") not in ENTITY_TYPES
            or item.get("object_type") not in ENTITY_TYPES
            or item.get("type") not in RELATION_SIGNATURES
            or not isinstance(item.get("subject"), str)
            or not isinstance(item.get("object"), str)
        ):
            raise ValueError("Некорректная связь")
    return data


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    # TODO: запрос к модели, разбор JSON, проверки по тексту чанка и словарю
    signatures = "\n".join(f"{kind}: {subject} -> {obj}" for kind, (subject, obj) in RELATION_SIGNATURES.items())
    messages = [
        {"role": "system", "content": (
            "Извлеки из текста сущности и явно описанные связи. Верни JSON по заданной схеме. "
            "Используй только указанные типы и направления связей:\n" + signatures + "\n"
            "Пример: деталь P-1042 заменена деталью P-1042B. "
            'Связь: {"subject_type":"Part","subject":"P-1042","type":"REPLACED_BY",'
            '"object_type":"Part","object":"P-1042B"}. Не придумывай факты.'
        )},
        {"role": "user", "content": chunk.text},
    ]
    data = None
    for _ in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA)
        try:
            data = _parse_response(response.content)
            break
        except (ValueError, TypeError):
            continue
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    if data is None:
        return result

    vocab = vocabulary()
    codes = set(find_codes(chunk.text))
    entities: dict[str, Entity] = {}

    def resolve(kind: str, raw: str) -> Entity | None:
        name = canonical_name(kind, raw, vocab)
        if name is None or (kind in CODE_TYPES and name not in codes):
            return None
        return Entity(kind, name)

    for item in data["entities"]:
        entity = resolve(item["type"], item["name"])
        if entity is None:
            result.dropped += 1
        else:
            entities[entity.node_id] = entity

    for item in data["relations"]:
        subject = resolve(item["subject_type"], item["subject"])
        obj = resolve(item["object_type"], item["object"])
        if subject is None or obj is None:
            result.dropped += 1
            continue
        entities[subject.node_id] = subject
        entities[obj.node_id] = obj
        result.relations.append(Relation(subject, item["type"], obj))
    result.entities = list(entities.values())
    return result
