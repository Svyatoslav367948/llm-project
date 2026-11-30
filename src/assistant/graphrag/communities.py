"""Сообщества графа и их сводки. Требование FR-3."""

from collections import defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for source, target, data in sorted(graph.edges(data=True)):
        weight = data.get("weight", 1)
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)

    if undirected.number_of_edges() == 0 or undirected.size(weight="weight") == 0:
        groups = [{node} for node in undirected]
    else:
        groups = nx.community.louvain_communities(undirected, weight="weight", seed=7)
    ordered = sorted((sorted(group) for group in groups), key=lambda nodes: nodes[0])
    return [Community(community_id=index, nodes=nodes) for index, nodes in enumerate(ordered)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    # TODO: собрать факты и подсчёты сообщества, попросить модель написать сводку
    subgraph = graph.subgraph(community.nodes)
    facts = []
    failures = defaultdict(int)
    for source, target, data in sorted(subgraph.edges(data=True)):
        weight = data.get("weight", 1)
        facts.append(f"{source} -{data['type']}-> {target}; число чанков: {weight}")
        if data["type"] == "FAILED":
            failures[target] += weight

    counts = [f"{node}: {count}" for node, count in sorted(failures.items())]
    messages = [
        {
            "role": "system",
            "content": (
                "Напиши сводку сообщества графа не длиннее 150 слов. Опиши сущности и связи. "
                "Используй только приведённые факты и готовые подсчёты; не придумывай числа. "
                "Веса FAILED означают число чанков, а не обязательно число независимых отказов."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Сущности: {', '.join(sorted(subgraph.nodes))}\n"
                f"Связи:\n{chr(10).join(facts) or 'нет'}\n"
                f"Сумма весов FAILED по узлам:\n{chr(10).join(counts) or 'нет'}"
            ),
        },
    ]
    response = llm.chat(messages)
    return " ".join(response.content.split()[:150])
