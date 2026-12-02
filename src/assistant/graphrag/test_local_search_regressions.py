"""Регрессионные проверки ответа по цепочке замен."""

import networkx as nx

from assistant.graphrag.search import local_search
from assistant.infra.schemas import Community, KnowledgeBase
from assistant.infra.testing import FakeLLM


def test_answer_names_last_part_in_two_step_replacement_chain():
    graph = nx.DiGraph()
    for part in ("P-2054", "P-2054B", "P-2054C"):
        graph.add_node(f"Part:{part}", name=part, type="Part", sources=[])
    graph.add_edge("Part:P-2054", "Part:P-2054B", type="REPLACED_BY", weight=1, sources=["one.md#0"])
    graph.add_edge("Part:P-2054B", "Part:P-2054C", type="REPLACED_BY", weight=1, sources=["two.md#0"])
    kb = KnowledgeBase(graph, [Community(0, list(graph.nodes))], {})

    answer = local_search("Чем заменена P-2054?", kb, FakeLLM(["Деталь P-2054 заменена на P-2054B."]))

    assert "P-2054C" in answer.text
    assert set(answer.sources) == {"one.md", "two.md"}
