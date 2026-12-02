"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники
    graph = kb.graph
    codes = find_codes(question)
    code_nodes = [f"{code_type(code)}:{code}" for code in codes]
    if any(node not in graph for node in code_nodes):
        return Answer("В базе знаний не найдено.", refused=True)

    anchors = set(code_nodes)
    anchors.update(f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary) if f"{kind}:{name}" in graph)
    if not anchors:
        return Answer("В базе знаний не найдено.", refused=True)

    undirected = graph.to_undirected(as_view=True)
    selected: set[tuple[str, str]] = set()

    def add_edges(a: str, b: str) -> None:
        for source, target in ((a, b), (b, a)):
            if graph.has_edge(source, target):
                selected.add((source, target))

    if len(anchors) == 1:
        anchor = next(iter(anchors))
        distances = nx.single_source_shortest_path_length(undirected, anchor, cutoff=2)
        for source, target in graph.edges:
            if source in distances and target in distances:
                selected.add((source, target))
    else:
        for start, end in combinations(sorted(anchors), 2):
            for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
                for source, target in zip(path, path[1:], strict=False):
                    add_edges(source, target)

        pending = [node for edge in selected for node in edge if graph.nodes[node].get("type") == "Part"]
        visited = set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            for successor, data in graph[node].items():
                if data.get("type") == "REPLACED_BY":
                    selected.add((node, successor))
                    pending.append(successor)

    facts: list[str] = []
    sources: set[str] = set()
    included_replacements: set[tuple[str, str]] = set()
    length = 0
    for source, target in sorted(selected):
        edge = graph.edges[source, target]
        fact = f"{graph.nodes[source]['name']} -{edge['type']}-> {graph.nodes[target]['name']}"
        numbered = f"{len(facts) + 1}. {fact}"
        if length + len(numbered) + (1 if facts else 0) > 3000:
            continue
        length += len(numbered) + (1 if facts else 0)
        facts.append(fact)
        sources.update(chunk.split('#', 1)[0] for chunk in edge.get("sources", []))
        if edge["type"] == "REPLACED_BY":
            included_replacements.add((source, target))
    if not facts:
        return Answer("В базе знаний не найдено.", refused=True)

    numbered_facts = "\n".join(f"{index}. {fact}" for index, fact in enumerate(facts, 1))
    response = llm.chat([
        {"role": "system", "content": (
            "Отвечай только по приведённым фактам графа. Если есть цепочка REPLACED_BY, "
            "укажи последнюю деталь цепочки. Если данных недостаточно, ответь: в базе знаний не найдено."
        )},
        {"role": "user", "content": f"Факты:\n{numbered_facts}\n\nВопрос: {question}"},
    ])
    text = response.content
    refused = "в базе знаний не найдено" in text.lower()
    # Модель может назвать старую деталь, даже когда в фактах есть её замена.
    # Называем конечные узлы только тогда, когда у них нет продолжения в полном графе.
    terminal_parts = {
        graph.nodes[target]["name"]
        for _, target in included_replacements
        if not any(data.get("type") == "REPLACED_BY" for data in graph[target].values())
    }
    missing_parts = sorted(terminal_parts - set(find_codes(text)))
    if not refused and missing_parts:
        text += "\nПоследняя деталь цепочки замены: " + ", ".join(missing_parts) + "."
    return Answer(
        text,
        sources=sorted(sources),
        facts=facts,
        refused=refused,
    )


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение
    partial_answers: list[str] = []
    sources: set[str] = set()
    for community in kb.communities:
        response = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ответь на вопрос только по сводке. Верни JSON с ответом answer и оценкой "
                        "полезности score от 0 до 10; если сводка не помогает, поставь 0."
                    ),
                },
                {"role": "user", "content": f"Сводка:\n{community.summary}\n\nВопрос: {question}"},
            ],
            json_schema=MAP_SCHEMA,
        )
        try:
            partial = json.loads(response.content)
        except (ValueError, TypeError):
            continue
        if not isinstance(partial, dict):
            continue
        answer, score = partial.get("answer"), partial.get("score")
        if not isinstance(answer, str) or not answer.strip() or type(score) is not int or not 0 < score <= 10:
            continue
        partial_answers.append(answer)
        subgraph = kb.graph.subgraph(community.nodes)
        for _, data in subgraph.nodes(data=True):
            sources.update(source.split("#", 1)[0] for source in data.get("sources", []))
        for _, _, data in subgraph.edges(data=True):
            sources.update(source.split("#", 1)[0] for source in data.get("sources", []))

    if not partial_answers:
        return Answer("В базе знаний не найдено.", refused=True)

    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Объедини частичные ответы и ответь на вопрос только по ним. "
                    "Не добавляй неподтверждённые факты. Если данных недостаточно, "
                    "ответь: в базе знаний не найдено."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\n\nЧастичные ответы:\n" + "\n".join(partial_answers)},
        ]
    )
    return Answer(
        response.content,
        sources=sorted(sources),
        refused="в базе знаний не найдено" in response.content.lower(),
    )
