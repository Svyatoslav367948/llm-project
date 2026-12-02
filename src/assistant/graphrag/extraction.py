"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes, normalize_code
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


def _explicit_replacements(text: str) -> set[tuple[str, str]]:
    """Направления замен, которые прямо указаны в тексте бюллетеня."""
    code = r"[PРpр][- ]?\d{4}[A-Za-zА-Яа-я]?"
    pattern = re.compile(
        rf"деталь\s+({code})[^.\n]*снята\s+с\s+производства\s*\.\s*"
        rf"вместо\s+не[её]\s+устанавливается\s+деталь\s+({code})",
        re.IGNORECASE,
    )
    found = set()
    for match in pattern.finditer(text):
        old, new = (normalize_code(value) for value in match.groups())
        if old and new and old != new:
            found.add((old, new))
    return found


def _model_texts(text: str, max_items: int = 4) -> list[str]:
    """Делит длинный маркированный список, сохраняя заголовки и окружающий текст."""
    lines = text.splitlines()
    items = [index for index, line in enumerate(lines) if line.lstrip().startswith("- ")]
    if len(items) <= max_items:
        return [text]
    all_items = set(items)
    pieces = []
    for offset in range(0, len(items), max_items):
        selected = set(items[offset : offset + max_items])
        pieces.append(
            "\n".join(line for index, line in enumerate(lines) if index not in all_items or index in selected)
        )
    return pieces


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
    vocab = vocabulary()
    messages = [
        {
            "role": "system",
            "content": (
                "Извлеки все сущности и явно описанные связи из каждого пункта и таблицы текста. "
                "Не пропускай повторяющиеся типы связей у разных деталей и ошибок. Верни JSON по заданной схеме. "
                "Используй только указанные типы и направления связей:\n" + signatures + "\n"
                "Типы: Model — модель оборудования; ProductLine — линейка; Part — номер детали; "
                "Component — вид узла; ErrorCode — код ошибки; Procedure — регламент; Supplier — поставщик. "
                "Строка 'в AR-210 установлен компрессор, деталь P-1010, поставщик КомпрессорМаш' "
                "даёт AR-210 HAS_PART P-1010, P-1010 IS_A компрессор, P-1010 SUPPLIED_BY КомпрессорМаш. "
                "Строка 'E-11 — отказ узла компрессор' даёт E-11 INDICATES компрессор. "
                "Строка 'на AR-210 отказал компрессор' даёт AR-210 FAILED компрессор. "
                "Регламент по ошибке E-11: E-11 FIXED_BY SP-101. "
                "Пример: деталь P-1042 заменена деталью P-1042B. "
                'Связь: {"subject_type":"Part","subject":"P-1042","type":"REPLACED_BY",'
                '"object_type":"Part","object":"P-1042B"}. Не придумывай факты.'
            ),
        },
        {
            "role": "user",
            "content": f"Словарь допустимых названий: {json.dumps(vocab, ensure_ascii=False)}\n\nТекст:\n{chunk.text}",
        },
    ]
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    extracted = []
    for text in _model_texts(chunk.text):
        messages = [
            messages[0],
            {
                "role": "user",
                "content": f"Словарь допустимых названий: {json.dumps(vocab, ensure_ascii=False)}\n\nТекст:\n{text}",
            },
        ]
        data = None
        for attempt in range(2):
            response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=2048)
            try:
                data = _parse_response(response.content)
                break
            except (ValueError, TypeError):
                if attempt == 0:
                    messages.append(
                        {"role": "user", "content": "Предыдущий ответ некорректен. Верни только JSON по схеме."}
                    )
        if data is None:
            return result
        extracted.append((data, text))

    replacements = _explicit_replacements(chunk.text)
    entities: dict[str, Entity] = {}

    def resolve(kind: str, raw: str) -> Entity | None:
        name = canonical_name(kind, raw, vocab)
        if name is None or (kind in CODE_TYPES and name not in codes):
            return None
        return Entity(kind, name)

    for data, text in extracted:
        codes = set(find_codes(text))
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
            if item["type"] == "REPLACED_BY" and (obj.name, subject.name) in replacements:
                subject, obj = obj, subject
            relation = Relation(subject, item["type"], obj)
            if not relation.matches_schema():
                reverse = Relation(obj, item["type"], subject)
                if not reverse.matches_schema():
                    result.dropped += 1
                    continue
                relation = reverse
            entities[subject.node_id] = subject
            entities[obj.node_id] = obj
            result.relations.append(relation)
    result.entities = list(entities.values())
    return result
