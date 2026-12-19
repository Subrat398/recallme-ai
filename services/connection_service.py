"""Intelligent Memory Connections: relationship storage and evidence-based discovery."""

from __future__ import annotations

from datetime import datetime
import logging
import math
from pathlib import Path
import re
from typing import Any

from google.genai import types

from database.db import get_connection
from database.models import Memory, MemoryRelationship
from services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
    _classify_gemini_error,
    _create_client,
)
from services.memory_service import (
    get_memories_by_ids,
    get_memory_by_id,
    list_memories,
)
from services.search_service import hybrid_search
from services.smart_memory_service import _extract_json_object, flatten_entities
from utils import config
from utils.helpers import clean_whitespace, truncate_text

logger = logging.getLogger(__name__)

_SYMMETRIC_TYPES: frozenset[str] = frozenset({"Related to", "Associated with"})
_TOKEN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
        "is", "it", "note", "notes", "of", "on", "or", "saved", "the", "to", "with",
    }
)

_REL_NORMALIZED_MAP: dict[str, str] = {
    rel.lower(): rel for rel in config.RELATIONSHIP_TYPES
}
for _rel in config.RELATIONSHIP_TYPES:
    _REL_NORMALIZED_MAP[_rel.lower().replace(" ", "_")] = _rel
    _REL_NORMALIZED_MAP[_rel.lower().replace(" ", "-")] = _rel

CONNECTION_SYSTEM_PROMPT = f"""You analyze factual connections between ONE new personal memory and a small set of candidate saved memories.

Allowed relationship_type values (exact strings):
{', '.join(config.RELATIONSHIP_TYPES)}

Rules you MUST follow:
1. Only output a relationship when there is clear, factual evidence supported directly by the provided summaries, tags, entities, or content (such as a shared person, course, technology, project, organization, place, or follow-up event).
2. NEVER invent facts, people, technologies, courses, or weak/generic links. Omit any candidate that does not have a meaningful, specific connection.
3. Output valid JSON matching this schema:
{{
  "connections": [
    {{
      "target_memory_id": 123,
      "relationship_type": "Related to",
      "explanation": "One concise factual sentence explaining why they are connected.",
      "confidence": 0.85
    }}
  ]
}}
4. If no strong factual relationship exists, return {{"connections": []}}.
5. Output raw JSON only with no extra text.
"""


def _current_iso_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normalize_relationship_type(raw_type: Any) -> str:
    """Validate and canonicalize a relationship type string."""
    if not isinstance(raw_type, str):
        raise ValueError("Relationship type must be a string.")
    key = " ".join(raw_type.strip().lower().split())
    canonical = _REL_NORMALIZED_MAP.get(key)
    if canonical is None:
        raise ValueError(
            f"Unsupported relationship type '{raw_type}'. "
            f"Allowed: {', '.join(config.RELATIONSHIP_TYPES)}."
        )
    return canonical


def validate_confidence_score(raw_conf: Any) -> float:
    """Validate that relationship confidence is a finite float within [0.0, 1.0]."""
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        raise ValueError("Confidence score must be a number between 0.0 and 1.0.")
    val = float(raw_conf)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError("Confidence score must be between 0.0 and 1.0.")
    return round(val, 4)


def _row_to_relationship(row: Any) -> MemoryRelationship:
    return MemoryRelationship(
        id=int(row["id"]),
        source_memory_id=int(row["source_memory_id"]),
        target_memory_id=int(row["target_memory_id"]),
        relationship_type=str(row["relationship_type"]),
        explanation=str(row["explanation"]),
        confidence=float(row["confidence"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def create_or_update_relationship(
    *,
    source_memory_id: int,
    target_memory_id: int,
    relationship_type: str,
    explanation: str,
    confidence: float,
    db_path: Path | None = None,
) -> MemoryRelationship:
    """Create or safely update a memory relationship without duplicating edges."""
    src_id = int(source_memory_id)
    tgt_id = int(target_memory_id)
    if src_id == tgt_id:
        raise ValueError("Self-referencing memory relationships are not allowed.")

    canonical_type = normalize_relationship_type(relationship_type)
    valid_conf = validate_confidence_score(confidence)
    cleaned_exp = truncate_text(" ".join(clean_whitespace(explanation).split()), max_chars=240)
    if not cleaned_exp:
        raise ValueError("Relationship explanation cannot be empty.")

    now_iso = _current_iso_timestamp()
    with get_connection(db_path) as conn:
        found_rows = conn.execute(
            "SELECT id FROM memories WHERE id IN (?, ?)",
            (src_id, tgt_id),
        ).fetchall()
        found_ids = {int(r["id"]) for r in found_rows}
        if src_id not in found_ids or tgt_id not in found_ids:
            raise ValueError("Both source and target memories must exist.")

        # Check exact existing edge or symmetric duplicate for symmetric types
        existing_row = conn.execute(
            """
            SELECT * FROM memory_relationships
            WHERE source_memory_id = ? AND target_memory_id = ? AND relationship_type = ?
            """,
            (src_id, tgt_id, canonical_type),
        ).fetchone()

        if existing_row is None and canonical_type in _SYMMETRIC_TYPES:
            existing_row = conn.execute(
                """
                SELECT * FROM memory_relationships
                WHERE source_memory_id = ? AND target_memory_id = ? AND relationship_type = ?
                """,
                (tgt_id, src_id, canonical_type),
            ).fetchone()

        if existing_row is not None:
            rel_id = int(existing_row["id"])
            conn.execute(
                """
                UPDATE memory_relationships
                SET explanation = ?, confidence = ?, updated_at = ?
                WHERE id = ?
                """,
                (cleaned_exp, valid_conf, now_iso, rel_id),
            )
            updated_row = conn.execute(
                "SELECT * FROM memory_relationships WHERE id = ?",
                (rel_id,),
            ).fetchone()
            return _row_to_relationship(updated_row)

        cursor = conn.execute(
            """
            INSERT INTO memory_relationships (
                source_memory_id, target_memory_id, relationship_type,
                explanation, confidence, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (src_id, tgt_id, canonical_type, cleaned_exp, valid_conf, now_iso, now_iso),
        )
        new_id = int(cursor.lastrowid)
        created_row = conn.execute(
            "SELECT * FROM memory_relationships WHERE id = ?",
            (new_id,),
        ).fetchone()
        return _row_to_relationship(created_row)


def delete_relationship(relationship_id: int, db_path: Path | None = None) -> bool:
    """Delete a single relationship row by ID."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM memory_relationships WHERE id = ?",
            (int(relationship_id),),
        )
        return int(cursor.rowcount) > 0


def clear_relationships_for_memory(
    memory_id: int,
    db_path: Path | None = None,
) -> int:
    """Remove all incoming and outgoing relationships attached to memory_id."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            DELETE FROM memory_relationships
            WHERE source_memory_id = ? OR target_memory_id = ?
            """,
            (int(memory_id), int(memory_id)),
        )
        return int(cursor.rowcount)


def get_related_memories(
    memory_id: int,
    min_confidence: float = 0.0,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve all related memories (incoming and outgoing) for a given memory ID."""
    mid = int(memory_id)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM memory_relationships
            WHERE (source_memory_id = ? OR target_memory_id = ?)
              AND confidence >= ?
            ORDER BY confidence DESC, id DESC
            """,
            (mid, mid, float(min_confidence)),
        ).fetchall()

    if not rows:
        return []

    relationships = [_row_to_relationship(r) for r in rows]
    other_ids = [
        rel.target_memory_id if rel.source_memory_id == mid else rel.source_memory_id
        for rel in relationships
    ]
    memories_by_id = get_memories_by_ids(other_ids, db_path=db_path)

    results: list[dict[str, Any]] = []
    for rel in relationships:
        is_outgoing = rel.source_memory_id == mid
        other_id = rel.target_memory_id if is_outgoing else rel.source_memory_id
        other_mem = memories_by_id.get(other_id)
        if other_mem is None:
            continue
        results.append(
            {
                "relationship": rel,
                "related_memory": other_mem,
                "relationship_type": rel.relationship_type,
                "explanation": rel.explanation,
                "confidence": rel.confidence,
                "direction": "outgoing" if is_outgoing else "incoming",
            }
        )
    return results


def list_all_relationships(
    memory_id: int | None = None,
    relationship_type: str | None = None,
    min_confidence: float = 0.0,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List hydrated relationships across the knowledge base with optional filters."""
    conditions: list[str] = ["confidence >= ?"]
    params: list[object] = [float(min_confidence)]

    if memory_id is not None:
        conditions.append("(source_memory_id = ? OR target_memory_id = ?)")
        params.extend([int(memory_id), int(memory_id)])
    if relationship_type and relationship_type != "All":
        conditions.append("relationship_type = ?")
        params.append(relationship_type)

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM memory_relationships
            WHERE {' AND '.join(conditions)}
            ORDER BY confidence DESC, id DESC
            """,
            params,
        ).fetchall()

    if not rows:
        return []

    rels = [_row_to_relationship(r) for r in rows]
    all_ids = [rel.source_memory_id for rel in rels] + [rel.target_memory_id for rel in rels]
    mem_map = get_memories_by_ids(all_ids, db_path=db_path)

    hydrated: list[dict[str, Any]] = []
    for rel in rels:
        src_mem = mem_map.get(rel.source_memory_id)
        tgt_mem = mem_map.get(rel.target_memory_id)
        if src_mem is None or tgt_mem is None:
            continue
        hydrated.append(
            {
                "relationship": rel,
                "source_memory": src_mem,
                "target_memory": tgt_mem,
            }
        )
    return hydrated


def _meaningful_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
    return {t for t in tokens if t not in _TOKEN_STOPWORDS}


def _collect_shared_evidence(
    source: Memory,
    candidate: Memory,
    semantic_score: float | None,
) -> dict[str, Any]:
    """Compare entities, people, tags, keywords, and semantic similarity between two memories."""
    shared_tags = sorted(set(source.tags) & set(candidate.tags))

    src_entities = {v.lower(): v for v in flatten_entities(source.entities)}
    cand_entities = {v.lower(): v for v in flatten_entities(candidate.entities)}
    if source.person:
        for p in source.person.split(","):
            if p.strip():
                src_entities[p.strip().lower()] = p.strip()
    if candidate.person:
        for p in candidate.person.split(","):
            if p.strip():
                cand_entities[p.strip().lower()] = p.strip()

    shared_entities = sorted(
        src_entities[k] for k in (set(src_entities.keys()) & set(cand_entities.keys()))
    )

    src_tokens = _meaningful_tokens(f"{source.title} {source.summary}")
    cand_tokens = _meaningful_tokens(f"{candidate.title} {candidate.summary}")
    shared_terms = sorted(src_tokens & cand_tokens)

    sem = float(semantic_score) if semantic_score is not None else 0.0
    has_evidence = bool(
        shared_entities
        or shared_tags
        or len(shared_terms) >= 2
        or sem >= 0.42
    )
    return {
        "has_evidence": has_evidence,
        "shared_tags": shared_tags,
        "shared_entities": shared_entities,
        "shared_terms": shared_terms[:6],
        "semantic_score": sem,
    }


def validate_relationship_payload(
    raw_text: str,
    *,
    source_memory_id: int,
    allowed_target_ids: set[int],
    min_confidence: float | None = None,
    max_connections: int | None = None,
) -> list[dict[str, Any]]:
    """Parse and strictly validate Gemini JSON relationship suggestions."""
    parsed = _extract_json_object(raw_text)
    if parsed is None:
        return []

    raw_items = parsed.get("connections")
    if not isinstance(raw_items, list):
        return []

    threshold = float(
        min_confidence if min_confidence is not None else config.CONNECTIONS_MIN_CONFIDENCE
    )
    cap = max(1, int(max_connections if max_connections is not None else config.CONNECTIONS_MAX_PER_MEMORY))

    validated: list[dict[str, Any]] = []
    seen_edges: set[tuple[int, str]] = set()

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_target = item.get("target_memory_id")
        if isinstance(raw_target, bool) or not isinstance(raw_target, (int, str)):
            continue
        try:
            target_id = int(raw_target)
        except ValueError:
            continue

        if target_id == source_memory_id or target_id not in allowed_target_ids:
            continue

        try:
            rel_type = normalize_relationship_type(item.get("relationship_type"))
            conf = validate_confidence_score(item.get("confidence"))
        except ValueError:
            continue

        if conf < threshold:
            continue

        raw_exp = item.get("explanation")
        if not isinstance(raw_exp, str):
            continue
        explanation = truncate_text(" ".join(clean_whitespace(raw_exp).split()), max_chars=220)
        if not explanation:
            continue

        edge_key = (target_id, rel_type)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)

        validated.append(
            {
                "target_memory_id": target_id,
                "relationship_type": rel_type,
                "explanation": explanation,
                "confidence": conf,
            }
        )
        if len(validated) >= cap:
            break

    return validated


def _format_memory_brief(memory: Memory, include_content: bool = False) -> str:
    lines = [
        f"Memory ID: {memory.id}",
        f"Title: {memory.title}",
        f"Category: {memory.category}",
        f"Date: {memory.created_at[:10]}",
    ]
    if memory.person:
        lines.append(f"People: {memory.person}")
    if memory.tags:
        lines.append(f"Tags: {', '.join(memory.tags)}")
    flat_ent = flatten_entities(memory.entities)
    if flat_ent:
        lines.append(f"Entities: {', '.join(flat_ent)}")
    if memory.summary:
        lines.append(f"Summary: {memory.summary}")
    if include_content:
        body = truncate_text(memory.extracted_text or memory.original_content, max_chars=500)
        lines.append(f"Excerpt: {body}")
    return "\n".join(lines)


def _build_connection_prompt(
    source: Memory,
    candidate_records: list[dict[str, Any]],
) -> str:
    blocks: list[str] = []
    for rec in candidate_records:
        cand: Memory = rec["memory"]
        ev = rec["evidence"]
        parts = [_format_memory_brief(cand, include_content=False)]
        if ev["shared_entities"]:
            parts.append(f"Shared Entities: {', '.join(ev['shared_entities'])}")
        if ev["shared_tags"]:
            parts.append(f"Shared Tags: {', '.join(ev['shared_tags'])}")
        blocks.append("\n".join(parts))

    return (
        "Source Memory:\n"
        f"{_format_memory_brief(source, include_content=True)}\n\n"
        "Candidate Saved Memories:\n"
        + "\n---\n".join(blocks)
        + "\n\nIdentify only strongly evidenced connections as JSON:"
    )


def discover_relationships_for_memory(
    memory: Memory,
    *,
    candidate_limit: int | None = None,
    min_confidence: float | None = None,
    max_connections: int | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
) -> list[MemoryRelationship]:
    """Find candidate related memories via hybrid search + evidence gate and classify via Gemini."""
    if not config.CONNECTIONS_ENABLED:
        return []

    resolved_limit = max(
        1, int(candidate_limit if candidate_limit is not None else config.CONNECTIONS_CANDIDATE_LIMIT)
    )
    query_text = " ".join(
        part
        for part in (
            memory.title,
            " ".join(flatten_entities(memory.entities)),
            " ".join(memory.tags),
            memory.summary or truncate_text(memory.extracted_text or memory.original_content, 250),
        )
        if part
    )
    if not clean_whitespace(query_text):
        return []

    hits = hybrid_search(
        query=truncate_text(query_text, max_chars=500),
        top_k=resolved_limit + 2,
        min_semantic_score=0.0,
        mode="hybrid",
        rerank=False,
        apply_rerank_threshold=False,
        db_path=db_path,
        chroma_dir=chroma_dir,
    )

    evidence_candidates: list[dict[str, Any]] = []
    for hit in hits:
        cand: Memory = hit["memory"]
        if cand.id == memory.id:
            continue
        ev = _collect_shared_evidence(memory, cand, hit.get("semantic_score"))
        if ev["has_evidence"]:
            evidence_candidates.append({"memory": cand, "evidence": ev})
        if len(evidence_candidates) >= resolved_limit:
            break

    if not evidence_candidates:
        return []

    if llm_client is None and not (api_key or config.is_gemini_configured()):
        return []

    prompt = _build_connection_prompt(memory, evidence_candidates)
    try:
        active_client, resolved_model = _create_client(
            api_key=api_key,
            model=model,
            client=llm_client,
            timeout_ms=15000,
        )
        try:
            response = active_client.models.generate_content(
                model=resolved_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=CONNECTION_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_output_tokens=500,
                    response_mime_type="application/json",
                ),
            )
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise _classify_gemini_error(exc, model_name=resolved_model) from exc
    except (LLMConfigurationError, LLMServiceError) as exc:
        logger.warning("Relationship discovery skipped for memory #%s: %s", memory.id, exc)
        return []

    raw_text = (getattr(response, "text", None) or "").strip()
    allowed_ids = {rec["memory"].id for rec in evidence_candidates}
    validated = validate_relationship_payload(
        raw_text,
        source_memory_id=memory.id,
        allowed_target_ids=allowed_ids,
        min_confidence=min_confidence,
        max_connections=max_connections,
    )
    if not validated:
        return []

    saved_rels: list[MemoryRelationship] = []
    for item in validated:
        rel = create_or_update_relationship(
            source_memory_id=memory.id,
            target_memory_id=item["target_memory_id"],
            relationship_type=item["relationship_type"],
            explanation=item["explanation"],
            confidence=item["confidence"],
            db_path=db_path,
        )
        saved_rels.append(rel)

    return saved_rels


def discover_all_missing_relationships(
    *,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
) -> dict[str, int]:
    """Scan existing memories cleanly in small batches to discover missing relationships."""
    memories = list_memories(db_path=db_path)
    if len(memories) < 2 or not config.CONNECTIONS_ENABLED:
        return {"memories_scanned": len(memories), "connections_created": 0}

    created_total = 0
    for mem in memories:
        existing = get_related_memories(mem.id, db_path=db_path)
        if len(existing) >= config.CONNECTIONS_MAX_PER_MEMORY:
            continue
        new_rels = discover_relationships_for_memory(
            mem,
            db_path=db_path,
            chroma_dir=chroma_dir,
            api_key=api_key,
            model=model,
            llm_client=llm_client,
        )
        created_total += len(new_rels)

    return {
        "memories_scanned": len(memories),
        "connections_created": created_total,
    }
