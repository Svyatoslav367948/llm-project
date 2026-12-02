"""Регрессионные проверки ошибок реального извлечения."""

import json

from assistant.graphrag.extraction import extract_chunk
from assistant.infra.schemas import Chunk
from assistant.infra.testing import FakeLLM


def _reply(subject_type, subject, relation, object_type, obj):
    return json.dumps(
        {
            "entities": [],
            "relations": [
                {
                    "subject_type": subject_type,
                    "subject": subject,
                    "type": relation,
                    "object_type": object_type,
                    "object": obj,
                }
            ],
        },
        ensure_ascii=False,
    )


def test_reversed_replacement_is_corrected_when_document_explicitly_names_replacement():
    chunk = Chunk("b#0", "b", "Деталь P-1042 снята с производства. Вместо неё устанавливается деталь P-1042B.")
    reply = _reply("Part", "P-1042B", "REPLACED_BY", "Part", "P-1042")
    result = extract_chunk(chunk, FakeLLM([reply]))
    relation = result.relations[0]
    assert (relation.subject.name, relation.object.name) == ("P-1042", "P-1042B")


def test_same_type_relation_is_not_reversed_without_evidence():
    chunk = Chunk("b#0", "b", "Детали P-1042 и P-1042B указаны в документе.")
    reply = _reply("Part", "P-1042B", "REPLACED_BY", "Part", "P-1042")
    relation = extract_chunk(chunk, FakeLLM([reply])).relations[0]
    assert (relation.subject.name, relation.object.name) == ("P-1042B", "P-1042")


def test_relation_with_reversed_schema_types_is_reoriented():
    chunk = Chunk("b#0", "b", "Поставщик детали P-1042B — ХолодКомплект.")
    reply = _reply("Supplier", "ХолодКомплект", "SUPPLIED_BY", "Part", "P-1042B")
    relation = extract_chunk(chunk, FakeLLM([reply])).relations[0]
    assert (relation.subject.node_id, relation.object.node_id) == ("Part:P-1042B", "Supplier:ХолодКомплект")


def test_retry_changes_prompt_to_avoid_reusing_cached_broken_response():
    chunk = Chunk("b#0", "b", "Деталь P-1042B.")
    llm = FakeLLM(["не JSON", '{"entities": [], "relations": []}'])
    extract_chunk(chunk, llm)
    assert len(llm.requests) == 2
    assert llm.requests[0]["messages"] != llm.requests[1]["messages"]


def test_long_list_is_split_without_losing_source_or_combining_items():
    text = "# Руководство AR-210\n" + "\n".join(f"- E-{number} — ошибка" for number in range(11, 17))
    chunk = Chunk("manual_AR-210.md#1", "manual_AR-210.md", text)
    first = json.dumps({"entities": [{"type": "ErrorCode", "name": "E-11"}], "relations": []})
    second = json.dumps({"entities": [{"type": "ErrorCode", "name": "E-16"}], "relations": []})
    llm = FakeLLM([first, second])

    result = extract_chunk(chunk, llm)

    assert len(llm.requests) == 2
    assert {entity.name for entity in result.entities} == {"E-11", "E-16"}
    assert result.chunk_id == chunk.chunk_id and result.doc_id == chunk.doc_id
    assert "E-11" in llm.requests[0]["messages"][-1]["content"]
    assert "E-16" not in llm.requests[0]["messages"][-1]["content"]
    assert "E-16" in llm.requests[1]["messages"][-1]["content"]
    assert "AR-210" in llm.requests[1]["messages"][-1]["content"]


def test_broken_second_list_segment_does_not_return_partial_extraction():
    text = "# Руководство AR-210\n" + "\n".join(f"- E-{number} — ошибка" for number in range(11, 17))
    chunk = Chunk("manual_AR-210.md#1", "manual_AR-210.md", text)
    llm = FakeLLM(['{"entities": [], "relations": []}', "ошибка", "ошибка"])

    result = extract_chunk(chunk, llm)

    assert len(llm.requests) == 3
    assert result.entities == [] and result.relations == []


def test_split_segment_rejects_a_code_only_present_in_another_segment():
    text = "# Список деталей\n" + "\n".join(f"- P-{number} — деталь" for number in range(1001, 1007))
    chunk = Chunk("manual.md#0", "manual.md", text)
    invented = json.dumps({"entities": [{"type": "Part", "name": "P-1006"}], "relations": []})
    result = extract_chunk(chunk, FakeLLM([invented, '{"entities": [], "relations": []}']))

    assert result.entities == [] and result.dropped == 1
