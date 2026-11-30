"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен
    graph = nx.DiGraph(conflicts=0)

    def add_entity(entity, chunk_id: str) -> None:
        if entity.node_id not in graph:
            graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=[])
        sources = graph.nodes[entity.node_id]["sources"]
        if chunk_id not in sources:
            sources.append(chunk_id)

    for result in results:
        for entity in result.entities:
            add_entity(entity, result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema():
                continue
            add_entity(relation.subject, result.chunk_id)
            add_entity(relation.object, result.chunk_id)
            source, target = relation.subject.node_id, relation.object.node_id
            if not graph.has_edge(source, target):
                graph.add_edge(source, target, type=relation.type, weight=0, sources=[])
            edge = graph.edges[source, target]
            if result.chunk_id not in edge["sources"]:
                edge["sources"].append(result.chunk_id)
                edge["weight"] = len(edge["sources"])

    for source, target, edge in list(graph.edges(data=True)):
        if (
            source == target
            or edge["type"] != "REPLACED_BY"
            or not graph.has_edge(source, target)
            or not graph.has_edge(target, source)
        ):
            continue
        reverse = graph.edges[target, source]
        if reverse["type"] != "REPLACED_BY":
            continue
        graph.graph["conflicts"] += 1
        if edge["weight"] <= reverse["weight"]:
            graph.remove_edge(source, target)
        if reverse["weight"] <= edge["weight"]:
            graph.remove_edge(target, source)

    return graph
