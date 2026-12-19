"""Personal Knowledge Graph construction, deduplication, filtering, and persistence (Phase 8 Update 3)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

from database.db import get_connection
from database.models import KnowledgeGraphEdge, KnowledgeGraphNode, Memory, MemoryRelationship, TimelineEvent
from services.connection_service import list_all_relationships
from services.memory_service import get_memories_by_ids, list_memories
from services.timeline_service import list_timeline_events
from utils import config
from utils.helpers import clean_whitespace

_ENTITY_TO_NODE_TYPE: dict[str, str] = {
    "people": "person",
    "organizations": "organization",
    "technologies": "technology",
    "courses": "course",
    "projects": "project",
    "places": "place",
}

_ENTITY_EDGE_LABELS: dict[str, tuple[str, str]] = {
    "person": ("MENTIONS_PERSON", "Mentions Person"),
    "organization": ("MENTIONS_ORG", "Mentions Organization"),
    "technology": ("MENTIONS_TECH", "Uses Technology"),
    "course": ("MENTIONS_COURSE", "References Course"),
    "project": ("MENTIONS_PROJECT", "Involves Project"),
    "place": ("MENTIONS_PLACE", "Mentions Place"),
}

_SYMMETRIC_REL_TYPES: frozenset[str] = frozenset({"Related to", "Associated with"})


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _entity_node_key(node_type: str, value: str) -> str:
    norm = " ".join(clean_whitespace(value).lower().split())
    return f"ent:{node_type}:{norm}"


def _sync_graph_tables(
    nodes: list[KnowledgeGraphNode],
    edges: list[KnowledgeGraphEdge],
    db_path: Path | None = None,
) -> None:
    """Safely persist deduplicated graph nodes and edges inside one SQLite transaction."""
    now_iso = _now_iso()
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM knowledge_graph_edges")
        conn.execute("DELETE FROM knowledge_graph_nodes")

        for node in nodes:
            meta = dict(node.metadata)
            meta["source_memory_ids"] = list(node.source_memory_ids)
            conn.execute(
                """
                INSERT OR IGNORE INTO knowledge_graph_nodes (
                    node_key, node_type, label, memory_id, metadata_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    node.node_key,
                    node.node_type,
                    node.label,
                    node.memory_id,
                    json.dumps(meta),
                    now_iso,
                ),
            )

        for edge in edges:
            meta = {
                "explanation": edge.explanation,
                "source_memory_ids": list(edge.source_memory_ids),
            }
            src_mem = edge.source_memory_ids[0] if edge.source_memory_ids else None
            conn.execute(
                """
                INSERT OR IGNORE INTO knowledge_graph_edges (
                    source_node_key, target_node_key, edge_type, label,
                    confidence, is_direct, source_memory_id, metadata_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.source_node_key,
                    edge.target_node_key,
                    edge.edge_type,
                    edge.label,
                    float(edge.confidence),
                    1 if edge.is_direct else 0,
                    src_mem,
                    json.dumps(meta),
                    now_iso,
                ),
            )


def build_knowledge_graph(
    *,
    entity_types: list[str] | tuple[str, ...] | None = None,
    relationship_types: list[str] | tuple[str, ...] | None = None,
    search_query: str = "",
    persist_cache: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Build a deduplicated, source-grounded Personal Knowledge Graph from saved data."""
    memories = list_memories(db_path=db_path)
    rels = list_all_relationships(db_path=db_path)
    timeline_rows = list_timeline_events(sort_order="newest", db_path=db_path)

    nodes_by_key: dict[str, KnowledgeGraphNode] = {}
    edges_by_key: dict[tuple[str, str, str], KnowledgeGraphEdge] = {}

    def _add_node(
        node_key: str,
        node_type: str,
        label: str,
        memory_id: int | None,
        source_memory_id: int | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        existing = nodes_by_key.get(node_key)
        if existing is None:
            src_ids = [source_memory_id] if source_memory_id is not None else []
            nodes_by_key[node_key] = KnowledgeGraphNode(
                node_key=node_key,
                node_type=node_type,
                label=label,
                memory_id=memory_id,
                source_memory_ids=src_ids,
                metadata=dict(metadata or {}),
            )
        else:
            if source_memory_id is not None and source_memory_id not in existing.source_memory_ids:
                existing.source_memory_ids.append(source_memory_id)

    def _add_edge(
        source_key: str,
        target_key: str,
        edge_type: str,
        label: str,
        *,
        confidence: float = 1.0,
        is_direct: bool = True,
        explanation: str = "",
        source_memory_ids: list[int] | None = None,
    ) -> None:
        if source_key == target_key:
            return
        dedup_key = (source_key, target_key, edge_type)
        reverse_key = (target_key, source_key, edge_type)
        if edge_type in _SYMMETRIC_REL_TYPES and reverse_key in edges_by_key:
            dedup_key = reverse_key
        existing = edges_by_key.get(dedup_key)
        src_ids = list(dict.fromkeys(int(x) for x in (source_memory_ids or [])))
        if existing is None:
            edges_by_key[dedup_key] = KnowledgeGraphEdge(
                source_node_key=dedup_key[0],
                target_node_key=dedup_key[1],
                edge_type=edge_type,
                label=label,
                confidence=round(float(confidence), 4),
                is_direct=bool(is_direct),
                explanation=explanation,
                source_memory_ids=src_ids,
            )
        else:
            for mid in src_ids:
                if mid not in existing.source_memory_ids:
                    existing.source_memory_ids.append(mid)
            existing.confidence = max(existing.confidence, round(float(confidence), 4))

    entity_key_lookup: dict[str, str] = {}

    # 1. Memories & extracted entities
    for mem in memories:
        mem_key = f"mem:{mem.id}"
        _add_node(
            mem_key,
            "memory",
            mem.title,
            memory_id=mem.id,
            source_memory_id=mem.id,
            metadata={
                "category": mem.category,
                "source_type": mem.source_type,
                "created_at": mem.created_at,
                "summary": mem.summary,
            },
        )

        # Manual person field
        if mem.person:
            for person_part in mem.person.split(","):
                cleaned_p = " ".join(clean_whitespace(person_part).split())
                if cleaned_p:
                    p_key = _entity_node_key("person", cleaned_p)
                    _add_node(p_key, "person", cleaned_p, memory_id=None, source_memory_id=mem.id)
                    entity_key_lookup[cleaned_p.lower()] = p_key
                    etype_code, elabel = _ENTITY_EDGE_LABELS["person"]
                    _add_edge(
                        mem_key,
                        p_key,
                        etype_code,
                        elabel,
                        confidence=1.0,
                        is_direct=True,
                        explanation=f"Memory #{mem.id} names {cleaned_p}.",
                        source_memory_ids=[mem.id],
                    )

        # Structured extracted entities
        for raw_etype, ntype in _ENTITY_TO_NODE_TYPE.items():
            for raw_val in (mem.entities or {}).get(raw_etype, []):
                cleaned_v = " ".join(clean_whitespace(raw_val).split())
                if not cleaned_v:
                    continue
                ekey = _entity_node_key(ntype, cleaned_v)
                _add_node(ekey, ntype, cleaned_v, memory_id=None, source_memory_id=mem.id)
                entity_key_lookup.setdefault(cleaned_v.lower(), ekey)
                etype_code, elabel = _ENTITY_EDGE_LABELS[ntype]
                _add_edge(
                    mem_key,
                    ekey,
                    etype_code,
                    elabel,
                    confidence=1.0,
                    is_direct=True,
                    explanation=f"Memory #{mem.id} mentions {cleaned_v}.",
                    source_memory_ids=[mem.id],
                )

    # 2. Memory-to-Memory Relationships
    for rel_row in rels:
        rel: MemoryRelationship = rel_row["relationship"]
        src_key = f"mem:{rel.source_memory_id}"
        tgt_key = f"mem:{rel.target_memory_id}"
        if src_key in nodes_by_key and tgt_key in nodes_by_key:
            _add_edge(
                src_key,
                tgt_key,
                rel.relationship_type,
                rel.relationship_type,
                confidence=rel.confidence,
                is_direct=False,
                explanation=rel.explanation,
                source_memory_ids=[rel.source_memory_id, rel.target_memory_id],
            )

    # 3. Timeline Events
    for tl_row in timeline_rows:
        ev: TimelineEvent = tl_row["event"]
        mem_key = f"mem:{ev.memory_id}"
        if mem_key not in nodes_by_key:
            continue
        evt_key = f"evt:{ev.id}"
        _add_node(
            evt_key,
            "timeline_event",
            ev.event_title,
            memory_id=ev.memory_id,
            source_memory_id=ev.memory_id,
            metadata={
                "event_date": ev.event_date,
                "date_precision": ev.date_precision,
                "event_date_display": tl_row["event_date_display"],
                "event_category": ev.event_category,
                "description": ev.event_description,
            },
        )
        _add_edge(
            mem_key,
            evt_key,
            "HAS_TIMELINE_EVENT",
            "Timeline Event",
            confidence=1.0,
            is_direct=True,
            explanation=f"{ev.event_title} ({tl_row['event_date_display']})",
            source_memory_ids=[ev.memory_id],
        )
        for ent_val in ev.entities:
            target_ekey = entity_key_lookup.get(ent_val.lower())
            if target_ekey and target_ekey in nodes_by_key:
                _add_edge(
                    evt_key,
                    target_ekey,
                    "INVOLVES_ENTITY",
                    "Involves",
                    confidence=1.0,
                    is_direct=True,
                    explanation=f"Timeline event involves {ent_val}.",
                    source_memory_ids=[ev.memory_id],
                )

    all_nodes = list(nodes_by_key.values())
    all_edges = list(edges_by_key.values())

    if persist_cache and config.KNOWLEDGE_GRAPH_ENABLED:
        _sync_graph_tables(all_nodes, all_edges, db_path=db_path)

    available_node_types = sorted({n.node_type for n in all_nodes})
    available_edge_types = sorted({e.label for e in all_edges})

    # Apply requested filters cleanly (always keep neighbor visibility if filtered by search or edge type)
    allowed_ntypes = (
        {t for t in entity_types if t and t != "All"}
        if entity_types
        else set(config.GRAPH_NODE_TYPES)
    )
    allowed_etypes = (
        {t for t in relationship_types if t and t != "All"}
        if relationship_types
        else None
    )
    search_q = clean_whitespace(search_query).lower()

    # Edge filter first
    filtered_edges = [
        e
        for e in all_edges
        if (allowed_etypes is None or e.label in allowed_etypes or e.edge_type in allowed_etypes)
    ]

    # Node type filter
    candidate_nodes = {
        n.node_key: n
        for n in all_nodes
        if n.node_type in allowed_ntypes
    }
    filtered_edges = [
        e
        for e in filtered_edges
        if e.source_node_key in candidate_nodes and e.target_node_key in candidate_nodes
    ]

    if allowed_etypes is not None:
        connected_keys = {e.source_node_key for e in filtered_edges} | {
            e.target_node_key for e in filtered_edges
        }
        candidate_nodes = {k: v for k, v in candidate_nodes.items() if k in connected_keys}

    if search_q:
        direct_matches = {
            k for k, node in candidate_nodes.items() if search_q in node.label.lower()
        }
        neighbor_keys = set(direct_matches)
        for edge in filtered_edges:
            if edge.source_node_key in direct_matches:
                neighbor_keys.add(edge.target_node_key)
            if edge.target_node_key in direct_matches:
                neighbor_keys.add(edge.source_node_key)
        candidate_nodes = {k: v for k, v in candidate_nodes.items() if k in neighbor_keys}
        filtered_edges = [
            e
            for e in filtered_edges
            if e.source_node_key in candidate_nodes and e.target_node_key in candidate_nodes
        ]

    by_node_type: dict[str, int] = {}
    for node in candidate_nodes.values():
        by_node_type[node.node_type] = by_node_type.get(node.node_type, 0) + 1

    by_edge_type: dict[str, int] = {}
    for edge in filtered_edges:
        by_edge_type[edge.label] = by_edge_type.get(edge.label, 0) + 1

    return {
        "nodes": list(candidate_nodes.values()),
        "edges": filtered_edges,
        "nodes_by_key": candidate_nodes,
        "stats": {
            "total_nodes": len(candidate_nodes),
            "total_edges": len(filtered_edges),
            "by_node_type": by_node_type,
            "by_edge_type": by_edge_type,
        },
        "available_node_types": available_node_types,
        "available_edge_types": available_edge_types,
    }


def get_node_details(
    node_key: str,
    graph: dict[str, Any],
    *,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Inspect a selected Knowledge Graph node, its connected edges, and linked memories."""
    nodes_by_key: dict[str, KnowledgeGraphNode] = graph.get("nodes_by_key", {})
    node = nodes_by_key.get(node_key)
    if node is None:
        return None

    connected_edges: list[dict[str, Any]] = []
    mem_ids: list[int] = list(node.source_memory_ids)
    for edge in graph.get("edges", []):
        if edge.source_node_key == node_key:
            neighbor = nodes_by_key.get(edge.target_node_key)
            direction = "outgoing"
        elif edge.target_node_key == node_key:
            neighbor = nodes_by_key.get(edge.source_node_key)
            direction = "incoming"
        else:
            continue
        if neighbor is None:
            continue
        for mid in edge.source_memory_ids:
            if mid not in mem_ids:
                mem_ids.append(mid)
        connected_edges.append(
            {
                "edge": edge,
                "neighbor": neighbor,
                "direction": direction,
            }
        )

    mem_map = get_memories_by_ids(mem_ids, db_path=db_path)
    source_memories: list[Memory] = [mem_map[mid] for mid in mem_ids if mid in mem_map]
    return {
        "node": node,
        "connections": connected_edges,
        "source_memories": source_memories,
    }
