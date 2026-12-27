"""Intelligent Duplicate Detection & Safe Memory Merging (Phase 7, Update 2)."""

from __future__ import annotations

from datetime import datetime
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable

from database.db import get_connection
from database.models import Memory, MemoryMergeRecord
from services.embedding_service import (
    build_memory_index_text,
    generate_embeddings,
    index_memory,
)
from services.memory_service import (
    _fetch_entities_for_memories,
    _fetch_tags_for_memories,
    _row_to_memory,
    _should_sync_vectors,
    _sync_memory_entities,
    _sync_memory_tags,
    _upsert_memory_fts,
    get_memory_by_id,
    list_all_tags,
)
from services.search_service import hybrid_search
from services.smart_memory_service import (
    ENTITY_TYPES,
    enrich_memory_content,
    validate_entities_dict,
)
from utils import config
from utils.helpers import (
    clean_whitespace,
    generate_fallback_summary,
    parse_tags,
    truncate_text,
)

logger = logging.getLogger(__name__)


def _current_iso_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normalize_comparison_text(text: str) -> str:
    """Normalize text for exact/near-exact duplicate comparisons (case and punctuation agnostic)."""
    cleaned = clean_whitespace(text).lower()
    tokens = re.findall(r"[^\W_]+", cleaned, flags=re.UNICODE)
    return " ".join(tokens)


def cleanup_staged_upload(staged_path: str | Path | None) -> bool:
    """Delete a temporary/staged upload file cleanly if it exists."""
    if not staged_path:
        return False
    target = Path(staged_path)
    if target.is_file():
        target.unlink(missing_ok=True)
        return True
    return False


def classify_duplicate_level(
    *,
    is_exact_match: bool,
    semantic_score: float | None,
    rerank_score: float | None,
    high_semantic: float | None = None,
    high_combo_semantic: float | None = None,
    high_rerank: float | None = None,
    medium_semantic: float | None = None,
    medium_combo_semantic: float | None = None,
    medium_rerank: float | None = None,
) -> tuple[str, str]:
    """Classify similarity using separate semantic cosine and Cross-Encoder logit thresholds."""
    if is_exact_match:
        return "high", "Exact or near-exact content match"

    h_sem = float(
        high_semantic if high_semantic is not None else config.DUPLICATE_HIGH_SEMANTIC_THRESHOLD
    )
    h_combo = float(
        high_combo_semantic
        if high_combo_semantic is not None
        else config.DUPLICATE_HIGH_COMBO_SEMANTIC
    )
    h_rr = float(
        high_rerank if high_rerank is not None else config.DUPLICATE_HIGH_RERANK_THRESHOLD
    )
    m_sem = float(
        medium_semantic
        if medium_semantic is not None
        else config.DUPLICATE_MEDIUM_SEMANTIC_THRESHOLD
    )
    m_combo = float(
        medium_combo_semantic
        if medium_combo_semantic is not None
        else config.DUPLICATE_MEDIUM_COMBO_SEMANTIC
    )
    m_rr = float(
        medium_rerank if medium_rerank is not None else config.DUPLICATE_MEDIUM_RERANK_THRESHOLD
    )

    sem = float(semantic_score) if semantic_score is not None else 0.0
    if sem >= h_sem or (sem >= h_combo and rerank_score is not None and float(rerank_score) >= h_rr):
        return "high", "High semantic & contextual similarity"

    if sem >= m_sem or (
        sem >= m_combo and rerank_score is not None and float(rerank_score) >= m_rr
    ):
        return "medium", "Possibly related memory with overlapping topic"

    return "low", "Distinct new memory"


def _find_exact_matching_ids(
    norm_new_body: str,
    norm_new_full: str,
    db_path: Path | None = None,
) -> set[int]:
    """Identify SQLite memory IDs whose normalized content matches verbatim."""
    if not norm_new_body:
        return set()
    matches: set[int] = set()
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, original_content, extracted_text FROM memories"
        ).fetchall()
    for row in rows:
        body = str(row["extracted_text"] or row["original_content"])
        norm_body = normalize_comparison_text(body)
        norm_full = normalize_comparison_text(f"{row['title']} {body}")
        if norm_body == norm_new_body or norm_full == norm_new_full:
            matches.add(int(row["id"]))
    return matches


def check_duplicate_memory(
    *,
    title: str,
    content: str,
    extracted_text: str | None = None,
    category: str | None = None,
    person: str = "",
    top_k: int | None = None,
    enabled: bool | None = None,
    rerank: bool | None = None,
    reranker_model: Any | None = None,
    high_semantic: float | None = None,
    high_combo_semantic: float | None = None,
    high_rerank: float | None = None,
    medium_semantic: float | None = None,
    medium_combo_semantic: float | None = None,
    medium_rerank: float | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
) -> dict[str, Any]:
    """Check whether similar or duplicate memories exist before saving a new memory."""
    is_enabled = config.DUPLICATE_DETECTION_ENABLED if enabled is None else bool(enabled)
    if not is_enabled:
        return {
            "enabled": False,
            "level": "low",
            "has_duplicates": False,
            "best_match": None,
            "candidates": [],
        }

    new_body = clean_whitespace(extracted_text if extracted_text is not None else content)
    cleaned_title = clean_whitespace(title)
    if not new_body and not cleaned_title:
        return {
            "enabled": True,
            "level": "low",
            "has_duplicates": False,
            "best_match": None,
            "candidates": [],
        }

    query_parts = [p for p in (cleaned_title, new_body, clean_whitespace(person)) if p]
    search_query = truncate_text(" ".join(query_parts), max_chars=900)
    resolved_top_k = max(
        1, int(top_k if top_k is not None else config.DUPLICATE_CANDIDATE_TOP_K)
    )

    norm_new_body = normalize_comparison_text(new_body)
    norm_new_full = normalize_comparison_text(f"{cleaned_title} {new_body}")
    exact_ids = _find_exact_matching_ids(norm_new_body, norm_new_full, db_path=db_path)

    hits = hybrid_search(
        query=search_query,
        top_k=resolved_top_k,
        min_semantic_score=0.0,
        mode="hybrid",
        rerank=rerank,
        candidate_top_k=max(resolved_top_k, config.RERANKER_CANDIDATE_TOP_K),
        apply_rerank_threshold=False,
        reranker_model=reranker_model,
        db_path=db_path,
        chroma_dir=chroma_dir,
    )

    hits_by_id: dict[int, dict[str, Any]] = {int(h["memory"].id): h for h in hits}
    for eid in exact_ids:
        if eid not in hits_by_id:
            mem = get_memory_by_id(eid, db_path=db_path)
            if mem is not None:
                hits_by_id[eid] = {
                    "memory": mem,
                    "semantic_score": 1.0,
                    "rrf_score": None,
                    "rerank_score": None,
                    "reranked": False,
                    "retrieval_sources": ["exact"],
                }

    flagged: list[dict[str, Any]] = []
    for mid, hit in hits_by_id.items():
        mem: Memory = hit["memory"]
        is_exact = mid in exact_ids
        sem_score = hit.get("semantic_score")
        if sem_score is None and is_exact:
            try:
                vecs = generate_embeddings([search_query, build_memory_index_text(mem)])
                if len(vecs) == 2 and len(vecs[0]) == len(vecs[1]):
                    dot = sum(float(a) * float(b) for a, b in zip(vecs[0], vecs[1]))
                    sem_score = float(max(0.0, min(1.0, dot))) if math.isfinite(dot) else 1.0
                else:
                    sem_score = 1.0
            except Exception:
                sem_score = 1.0

        rr_score = hit.get("rerank_score")
        level, reason = classify_duplicate_level(
            is_exact_match=is_exact,
            semantic_score=sem_score,
            rerank_score=rr_score,
            high_semantic=high_semantic,
            high_combo_semantic=high_combo_semantic,
            high_rerank=high_rerank,
            medium_semantic=medium_semantic,
            medium_combo_semantic=medium_combo_semantic,
            medium_rerank=medium_rerank,
        )
        if level in ("high", "medium"):
            flagged.append(
                {
                    "memory": mem,
                    "level": level,
                    "reason": reason,
                    "is_exact_match": is_exact,
                    "semantic_score": float(sem_score) if sem_score is not None else None,
                    "rerank_score": float(rr_score) if rr_score is not None else None,
                    "rrf_score": (
                        float(hit["rrf_score"]) if hit.get("rrf_score") is not None else None
                    ),
                    "retrieval_sources": list(hit.get("retrieval_sources") or []),
                }
            )

    severity_rank = {"high": 2, "medium": 1}
    flagged.sort(
        key=lambda c: (
            severity_rank.get(c["level"], 0),
            1 if c["is_exact_match"] else 0,
            c["semantic_score"] if c["semantic_score"] is not None else -1.0,
            c["rerank_score"] if c["rerank_score"] is not None else -99.0,
        ),
        reverse=True,
    )

    overall_level = flagged[0]["level"] if flagged else "low"
    return {
        "enabled": True,
        "level": overall_level,
        "has_duplicates": bool(flagged),
        "best_match": flagged[0] if flagged else None,
        "candidates": flagged,
    }


def _combine_entities(
    existing_entities: dict[str, list[str]],
    *extra_dicts: dict[str, list[str]] | None,
) -> dict[str, list[str]]:
    """Merge entity dictionaries preserving all unique values across types."""
    merged: dict[str, list[str]] = {
        etype: list(existing_entities.get(etype, [])) for etype in ENTITY_TYPES
    }
    for extra in extra_dicts:
        if not extra:
            continue
        for etype in ENTITY_TYPES:
            merged[etype].extend(extra.get(etype, []))
    return validate_entities_dict(merged)


def _deterministic_merged_summary(
    existing_summary: str,
    existing_body: str,
    added_body: str,
    max_chars: int | None = None,
) -> str:
    """Build a safe fallback summary from existing and added content without inventing facts."""
    limit = max(60, int(max_chars or config.SMART_SUMMARY_MAX_CHARS))
    base = clean_whitespace(existing_summary) or generate_fallback_summary(
        existing_body, max_length=limit // 2
    )
    addition = generate_fallback_summary(added_body, max_length=limit // 2)
    if not addition or normalize_comparison_text(addition) in normalize_comparison_text(base):
        return truncate_text(base, max_chars=limit)
    combined = f"{base.rstrip('.')} — {addition}"
    return truncate_text(" ".join(combined.split()), max_chars=limit)


def merge_memories(
    *,
    target_memory_id: int,
    new_title: str,
    new_content: str,
    new_extracted_text: str | None = None,
    new_person: str = "",
    new_tags: str | list[str] | None = None,
    new_entities: dict[str, list[str]] | None = None,
    new_source_type: str = "text",
    staged_upload_path: str | Path | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    sync_vector: bool = True,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
    _transaction_hook: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Safely merge new information into an existing memory atomically with audit history."""
    existing = get_memory_by_id(target_memory_id, db_path=db_path)
    if existing is None:
        raise ValueError(f"Target memory #{target_memory_id} was not found.")

    cleaned_new_title = clean_whitespace(new_title) or existing.title
    cleaned_new_original = clean_whitespace(new_content)
    cleaned_new_extracted = (
        clean_whitespace(new_extracted_text)
        if new_extracted_text is not None
        else cleaned_new_original
    )
    if not cleaned_new_original and not cleaned_new_extracted:
        raise ValueError("New memory content to merge cannot be empty.")

    merged_at = _current_iso_timestamp()
    date_tag = merged_at[:10]

    existing_body = existing.extracted_text or existing.original_content
    new_body = cleaned_new_extracted or cleaned_new_original

    if normalize_comparison_text(new_body) == normalize_comparison_text(existing_body):
        combined_original = existing.original_content
        combined_extracted = existing.extracted_text
    else:
        header = f"[Merged update - {date_tag}"
        if cleaned_new_title and cleaned_new_title.lower() != existing.title.lower():
            header = f"{header} ({cleaned_new_title})"
        header = f"{header}]"

        combined_original = f"{existing.original_content}\n\n{header}\n{cleaned_new_original}"
        base_extracted = existing.extracted_text or existing.original_content
        combined_extracted = f"{base_extracted}\n\n{header}\n{new_body}"

    # Combine person values cleanly without losing existing people
    existing_people = [p.strip() for p in existing.person.split(",") if p.strip()]
    added_people = [p.strip() for p in clean_whitespace(new_person).split(",") if p.strip()]
    seen_people: set[str] = set()
    merged_people: list[str] = []
    for p in existing_people + added_people:
        if p.lower() not in seen_people:
            seen_people.add(p.lower())
            merged_people.append(p)
    combined_person = ", ".join(merged_people)

    # Generate combined summary, extra tags, and extra entities via single-memory Gemini call
    existing_vocab = list_all_tags(db_path=db_path)
    ai_res = enrich_memory_content(
        title=existing.title,
        content=combined_extracted or combined_original,
        category=existing.category,
        person=combined_person,
        source_type=existing.source_type,
        existing_tags=existing_vocab,
        api_key=api_key,
        model=model,
        client=llm_client,
    )

    if ai_res.get("enriched") and ai_res.get("summary"):
        merged_summary = str(ai_res["summary"])
    else:
        merged_summary = _deterministic_merged_summary(
            existing.summary, existing_body, new_body
        )

    combined_tags = parse_tags(
        list(existing.tags)
        + parse_tags(new_tags)
        + list(ai_res.get("tags") or [])
    )
    combined_entities = _combine_entities(
        existing.entities,
        validate_entities_dict(new_entities) if new_entities else None,
        validate_entities_dict(ai_res.get("entities") or {}),
    )

    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE memories
            SET original_content = ?,
                extracted_text = ?,
                summary = ?,
                person = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                combined_original,
                combined_extracted,
                merged_summary,
                combined_person,
                merged_at,
                existing.id,
            ),
        )
        _sync_memory_tags(conn, existing.id, combined_tags)
        _sync_memory_entities(conn, existing.id, combined_entities)
        _upsert_memory_fts(
            conn=conn,
            memory_id=existing.id,
            title=existing.title,
            content=combined_extracted or combined_original,
            summary=merged_summary,
            person=combined_person,
            tags=combined_tags,
            entities=combined_entities,
        )
        merge_cursor = conn.execute(
            """
            INSERT INTO memory_merge_history (
                target_memory_id, merged_title, added_content,
                added_source_type, merged_summary, merged_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                existing.id,
                cleaned_new_title,
                new_body,
                new_source_type,
                merged_summary,
                merged_at,
            ),
        )
        merge_record_id = int(merge_cursor.lastrowid)
        if _transaction_hook is not None:
            _transaction_hook(conn)

    updated = get_memory_by_id(existing.id, db_path=db_path)
    if updated is None:
        raise RuntimeError("Merged memory could not be loaded after transaction.")

    if _should_sync_vectors(sync_vector, db_path, chroma_dir):
        try:
            index_memory(updated, chroma_dir=chroma_dir, db_path=db_path, api_key=api_key)
        except Exception as exc:
            logger.warning("Failed to re-index merged memory #%s in vector store: %s", updated.id, exc)

    cleanup_staged_upload(staged_upload_path)
    logger.info("Merged update into memory #%s (merge_record_id=%s)", updated.id, merge_record_id)
    return {
        "memory": updated,
        "merge_record_id": merge_record_id,
        "used_ai_summary": bool(ai_res.get("enriched") and ai_res.get("summary")),
    }


def get_merge_history(
    memory_id: int,
    db_path: Path | None = None,
) -> list[MemoryMergeRecord]:
    """Return chronological merge audit history (newest first) for a memory."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, target_memory_id, merged_title, added_content,
                   added_source_type, merged_summary, merged_at
            FROM memory_merge_history
            WHERE target_memory_id = ?
            ORDER BY id DESC
            """,
            (int(memory_id),),
        ).fetchall()

    return [
        MemoryMergeRecord(
            id=int(row["id"]),
            target_memory_id=int(row["target_memory_id"]),
            merged_title=str(row["merged_title"]),
            added_content=str(row["added_content"]),
            added_source_type=str(row["added_source_type"]),
            merged_summary=str(row["merged_summary"]),
            merged_at=str(row["merged_at"]),
        )
        for row in rows
    ]
