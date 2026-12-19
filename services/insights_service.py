"""Real SQLite-backed Personal Insights computation for Dashboard (Phase 8 Update 6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from database.db import get_connection
from database.models import Memory, MemoryRelationship
from services.connection_service import list_all_relationships
from services.timeline_service import get_timeline_stats


def _top_entity_counts(
    entity_type: str,
    *,
    limit: int = 8,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Aggregate normalized entity mention counts strictly from saved memory_entities."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT entity_value, COUNT(DISTINCT memory_id) AS cnt
            FROM memory_entities
            WHERE entity_type = ?
            GROUP BY lower(entity_value)
            ORDER BY cnt DESC, entity_value ASC
            LIMIT ?
            """,
            (entity_type, max(1, int(limit))),
        ).fetchall()
    return [{"name": str(r["entity_value"]), "mentions": int(r["cnt"])} for r in rows]


def _top_people_counts(
    *,
    limit: int = 8,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Combine memory.person and extracted people entities without double-counting per memory."""
    memory_ids_by_person: dict[str, tuple[str, set[int]]] = {}

    with get_connection(db_path) as conn:
        ent_rows = conn.execute(
            """
            SELECT memory_id, entity_value
            FROM memory_entities
            WHERE entity_type = 'people'
            """
        ).fetchall()
        for r in ent_rows:
            val = str(r["entity_value"]).strip()
            if not val:
                continue
            key = val.lower()
            display, mids = memory_ids_by_person.setdefault(key, (val, set()))
            mids.add(int(r["memory_id"]))

        mem_rows = conn.execute(
            "SELECT id, person FROM memories WHERE trim(person) != ''"
        ).fetchall()
        for r in mem_rows:
            mid = int(r["id"])
            for part in str(r["person"]).split(","):
                val = part.strip()
                if not val:
                    continue
                key = val.lower()
                display, mids = memory_ids_by_person.setdefault(key, (val, set()))
                mids.add(mid)

    ranked = sorted(
        (
            {"name": display, "mentions": len(mids)}
            for display, mids in memory_ids_by_person.values()
        ),
        key=lambda item: (-item["mentions"], item["name"].lower()),
    )
    return ranked[: max(1, int(limit))]


def get_personal_insights(
    *,
    limit: int = 6,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Compute strictly grounded personal insights from actual saved SQLite records."""
    cap = max(1, int(limit))
    top_technologies = _top_entity_counts("technologies", limit=cap, db_path=db_path)
    top_people = _top_people_counts(limit=cap, db_path=db_path)
    active_projects = _top_entity_counts("projects", limit=cap, db_path=db_path)
    top_courses = _top_entity_counts("courses", limit=cap, db_path=db_path)

    with get_connection(db_path) as conn:
        area_rows = conn.execute(
            """
            SELECT category, COUNT(*) AS cnt
            FROM memories
            GROUP BY category
            ORDER BY cnt DESC, category ASC
            LIMIT ?
            """,
            (cap,),
        ).fetchall()
        knowledge_areas = [
            {"category": str(r["category"]), "memories": int(r["cnt"])}
            for r in area_rows
        ]

        tag_rows = conn.execute(
            """
            SELECT t.tag_name, COUNT(DISTINCT mt.memory_id) AS cnt
            FROM tags t
            JOIN memory_tags mt ON mt.tag_id = t.id
            GROUP BY t.id
            ORDER BY cnt DESC, t.tag_name ASC
            LIMIT ?
            """,
            (cap,),
        ).fetchall()
        top_tags = [{"tag": str(r["tag_name"]), "memories": int(r["cnt"])} for r in tag_rows]

    all_rels = list_all_relationships(db_path=db_path)
    sorted_rels = sorted(
        all_rels,
        key=lambda r: (r["relationship"].updated_at, r["relationship"].id),
        reverse=True,
    )
    recent_relationships: list[dict[str, Any]] = []
    connected_seen: set[int] = set()
    recently_connected_memories: list[dict[str, Any]] = []

    for row in sorted_rels[:cap]:
        rel: MemoryRelationship = row["relationship"]
        src: Memory = row["source_memory"]
        tgt: Memory = row["target_memory"]
        recent_relationships.append(
            {
                "relationship_id": rel.id,
                "source_id": src.id,
                "source_title": src.title,
                "target_id": tgt.id,
                "target_title": tgt.title,
                "relationship_type": rel.relationship_type,
                "explanation": rel.explanation,
                "confidence": rel.confidence,
                "updated_at": rel.updated_at,
            }
        )
        for mem in (src, tgt):
            if mem.id not in connected_seen and len(recently_connected_memories) < cap:
                connected_seen.add(mem.id)
                recently_connected_memories.append(
                    {
                        "memory_id": mem.id,
                        "title": mem.title,
                        "category": mem.category,
                        "updated_at": rel.updated_at,
                    }
                )

    timeline_stats = get_timeline_stats(db_path=db_path)

    return {
        "top_technologies": top_technologies,
        "top_people": top_people,
        "active_projects": active_projects,
        "top_courses": top_courses,
        "knowledge_areas": knowledge_areas,
        "top_tags": top_tags,
        "recent_relationships": recent_relationships,
        "recently_connected_memories": recently_connected_memories,
        "total_relationships": len(all_rels),
        "timeline_stats": timeline_stats,
    }
