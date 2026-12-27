"""Hybrid Search service combining ChromaDB semantic search and SQLite FTS5 via RRF."""

from __future__ import annotations

from datetime import date
import logging
from pathlib import Path
import re
import sqlite3
from typing import Any

from database.db import _sync_existing_memories_to_fts, get_connection
from services.embedding_service import semantic_search
from services.memory_service import (
    _fts_table_exists,
    get_memories_by_ids,
    sync_sqlite_to_vector_store,
)
from services.reranker_service import rerank_candidates
from utils import config
from utils.helpers import clean_whitespace

logger = logging.getLogger(__name__)

# Common conversational filler words stripped from FTS5 OR queries unless all tokens are filler
_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "all", "an", "and", "any", "are", "as", "at",
        "be", "been", "by", "can", "could", "did", "do", "does",
        "find", "for", "from", "give", "had", "has", "have", "how",
        "i", "in", "is", "it", "list", "me", "memories", "memory",
        "my", "note", "notes", "of", "on", "or", "our", "said",
        "save", "saved", "say", "show", "tell", "that", "the",
        "these", "this", "those", "to", "was", "we", "were",
        "what", "when", "where", "which", "who", "whom", "why",
        "with", "would", "you", "your",
    }
)


def build_fts5_query(raw_query: str) -> str:
    """Convert raw user input into a safe, punctuation-proof FTS5 MATCH expression."""
    cleaned = clean_whitespace(raw_query)
    if not cleaned:
        return ""

    # Split into alphanumeric tokens (ignores punctuation, quotes, FTS operators)
    tokens = re.findall(r"[^\W_]+", cleaned.lower(), flags=re.UNICODE)
    if not tokens:
        return ""

    # Deduplicate preserving order
    unique_tokens = list(dict.fromkeys(tokens))
    meaningful = [tok for tok in unique_tokens if tok not in _FTS_STOPWORDS]
    selected = meaningful if meaningful else unique_tokens

    # Quote every token so FTS5 reserved keywords (AND, OR, NOT, NEAR) are treated literally
    return " OR ".join(f'"{tok}"' for tok in selected)


def _keyword_search_like_fallback(
    conn: sqlite3.Connection,
    raw_query: str,
    top_k: int,
    category: str | None,
    source_type: str | None,
    start_date: date | None,
    end_date: date | None,
) -> list[dict[str, Any]]:
    """Safe parameterized LIKE fallback if SQLite FTS5 is unavailable."""
    tokens = re.findall(r"[^\W_]+", raw_query.lower(), flags=re.UNICODE)
    if not tokens:
        return []
    meaningful = [t for t in dict.fromkeys(tokens) if t not in _FTS_STOPWORDS] or tokens[:5]

    conditions: list[str] = []
    params: list[object] = []

    token_clauses = []
    for tok in meaningful[:8]:
        like_term = f"%{tok}%"
        token_clauses.append(
            "(m.title LIKE ? OR m.extracted_text LIKE ? OR m.original_content LIKE ? "
            "OR m.summary LIKE ? OR m.person LIKE ? OR EXISTS ("
            "SELECT 1 FROM memory_entities me WHERE me.memory_id = m.id AND me.entity_value LIKE ?))"
        )
        params.extend([like_term] * 6)
    conditions.append(f"({' OR '.join(token_clauses)})")

    if category and category != "All":
        conditions.append("m.category = ?")
        params.append(category)
    if source_type and source_type != "All":
        conditions.append("m.source_type = ?")
        params.append(source_type)
    if start_date is not None:
        conditions.append("substr(m.created_at, 1, 10) >= ?")
        params.append(start_date.isoformat())
    if end_date is not None:
        conditions.append("substr(m.created_at, 1, 10) <= ?")
        params.append(end_date.isoformat())

    params.append(max(1, int(top_k)))
    rows = conn.execute(
        f"""
        SELECT m.id, m.extracted_text, m.original_content, m.summary
        FROM memories m
        WHERE {' AND '.join(conditions)}
        ORDER BY m.created_at DESC, m.id DESC
        LIMIT ?
        """,
        params,
    ).fetchall()

    results: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        snippet = row["extracted_text"] or row["summary"] or row["original_content"]
        results.append(
            {
                "memory_id": int(row["id"]),
                "rank": idx,
                "bm25_score": None,
                "matched_text": str(snippet)[:240],
            }
        )
    return results


def keyword_search(
    query: str,
    top_k: int | None = None,
    category: str | None = None,
    source_type: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run SQLite FTS5 BM25 keyword search across memory titles, content, summary, person, and tags."""
    resolved_top_k = max(1, int(top_k if top_k is not None else config.KEYWORD_TOP_K))
    fts_query = build_fts5_query(query)
    if not fts_query:
        return []

    with get_connection(db_path) as conn:
        if not _fts_table_exists(conn):
            return _keyword_search_like_fallback(
                conn=conn,
                raw_query=query,
                top_k=resolved_top_k,
                category=category,
                source_type=source_type,
                start_date=start_date,
                end_date=end_date,
            )

        # Ensure any pre-existing SQLite records not yet in FTS5 are indexed safely
        _sync_existing_memories_to_fts(conn)

        conditions: list[str] = ["memories_fts MATCH ?"]
        params: list[object] = [fts_query]

        if category and category != "All":
            conditions.append("m.category = ?")
            params.append(category)
        if source_type and source_type != "All":
            conditions.append("m.source_type = ?")
            params.append(source_type)
        if start_date is not None:
            conditions.append("substr(m.created_at, 1, 10) >= ?")
            params.append(start_date.isoformat())
        if end_date is not None:
            conditions.append("substr(m.created_at, 1, 10) <= ?")
            params.append(end_date.isoformat())

        params.append(resolved_top_k)

        # BM25 column weights: title=3.0, content=1.5, summary=1.8, person=1.2, tags=2.0, entities=1.8
        rows = conn.execute(
            f"""
            SELECT
                m.id AS memory_id,
                bm25(memories_fts, 3.0, 1.5, 1.8, 1.2, 2.0, 1.8) AS bm25_score,
                snippet(memories_fts, 1, '', '', '...', 24) AS content_snippet,
                m.extracted_text,
                m.summary,
                m.original_content
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.rowid
            WHERE {' AND '.join(conditions)}
            ORDER BY bm25_score ASC, m.created_at DESC, m.id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

    results: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        snippet = (
            row["content_snippet"]
            or row["extracted_text"]
            or row["summary"]
            or row["original_content"]
        )
        results.append(
            {
                "memory_id": int(row["memory_id"]),
                "rank": idx,
                "bm25_score": float(row["bm25_score"]),
                "matched_text": str(snippet or ""),
            }
        )
    return results


def reciprocal_rank_fusion(
    semantic_hits: list[dict[str, Any]],
    keyword_hits: list[dict[str, Any]],
    rrf_k: int | None = None,
    semantic_weight: float | None = None,
    keyword_weight: float | None = None,
) -> list[dict[str, Any]]:
    """Fuse semantic and keyword candidate lists using Reciprocal Rank Fusion (RRF)."""
    k = max(1, int(rrf_k if rrf_k is not None else config.RRF_K))
    w_sem = float(
        semantic_weight if semantic_weight is not None else config.HYBRID_SEMANTIC_WEIGHT
    )
    w_kw = float(
        keyword_weight if keyword_weight is not None else config.HYBRID_KEYWORD_WEIGHT
    )

    fused: dict[int, dict[str, Any]] = {}

    for rank, hit in enumerate(semantic_hits, start=1):
        memory_id = int(hit["memory_id"])
        contribution = w_sem / (k + rank)
        entry = fused.setdefault(
            memory_id,
            {
                "memory_id": memory_id,
                "rrf_score": 0.0,
                "semantic_score": None,
                "bm25_score": None,
                "semantic_rank": None,
                "keyword_rank": None,
                "retrieval_sources": [],
                "matched_text": "",
            },
        )
        entry["rrf_score"] += contribution
        entry["semantic_rank"] = rank
        entry["semantic_score"] = float(hit["score"]) if "score" in hit else None
        if "semantic" not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append("semantic")
        if not entry["matched_text"] and hit.get("matched_text"):
            entry["matched_text"] = str(hit["matched_text"])

    for rank, hit in enumerate(keyword_hits, start=1):
        memory_id = int(hit["memory_id"])
        contribution = w_kw / (k + rank)
        entry = fused.setdefault(
            memory_id,
            {
                "memory_id": memory_id,
                "rrf_score": 0.0,
                "semantic_score": None,
                "bm25_score": None,
                "semantic_rank": None,
                "keyword_rank": None,
                "retrieval_sources": [],
                "matched_text": "",
            },
        )
        entry["rrf_score"] += contribution
        entry["keyword_rank"] = rank
        entry["bm25_score"] = hit.get("bm25_score")
        if "keyword" not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append("keyword")
        if not entry["matched_text"] and hit.get("matched_text"):
            entry["matched_text"] = str(hit["matched_text"])

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            item["rrf_score"],
            len(item["retrieval_sources"]),
            item["semantic_score"] if item["semantic_score"] is not None else -1.0,
            item["memory_id"],
        ),
        reverse=True,
    )
    return ranked


def hybrid_search(
    query: str,
    top_k: int = 5,
    semantic_top_k: int | None = None,
    keyword_top_k: int | None = None,
    min_semantic_score: float = 0.0,
    rrf_k: int | None = None,
    semantic_weight: float | None = None,
    keyword_weight: float | None = None,
    category: str | None = None,
    source_type: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    mode: str = "hybrid",
    rerank: bool | None = None,
    candidate_top_k: int | None = None,
    rerank_threshold: float | None = None,
    apply_rerank_threshold: bool = False,
    rerank_batch_size: int | None = None,
    reranker_model: Any | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run semantic, keyword, or RRF hybrid retrieval with optional Cross-Encoder reranking."""
    cleaned_query = clean_whitespace(query)
    if not cleaned_query or not re.search(r"[^\W_]", cleaned_query, flags=re.UNICODE):
        return []

    should_rerank = (
        (mode == "hybrid" and config.RERANKER_ENABLED)
        if rerank is None
        else bool(rerank)
    )
    resolved_top_k = max(1, int(top_k))
    pool_k = (
        max(
            resolved_top_k,
            int(
                candidate_top_k
                if candidate_top_k is not None
                else config.RERANKER_CANDIDATE_TOP_K
            ),
        )
        if should_rerank
        else resolved_top_k
    )

    sem_k = max(
        pool_k,
        int(semantic_top_k if semantic_top_k is not None else config.SEMANTIC_TOP_K),
    )
    kw_k = max(
        pool_k,
        int(keyword_top_k if keyword_top_k is not None else config.KEYWORD_TOP_K),
    )
    if start_date is not None or end_date is not None:
        sem_k = max(sem_k * 2, sem_k)

    semantic_hits: list[dict[str, Any]] = []
    keyword_hits: list[dict[str, Any]] = []

    if mode in ("hybrid", "semantic"):
        # Only try semantic search if query contains searchable text; in hybrid mode, degrade safely to FTS5 if vector search errors
        try:
            sync_sqlite_to_vector_store(db_path=db_path, chroma_dir=chroma_dir)
            semantic_hits = semantic_search(
                query=cleaned_query,
                top_k=sem_k,
                category=category,
                source_type=source_type,
                min_score=min_semantic_score,
                chroma_dir=chroma_dir,
                db_path=db_path,
            )
        except Exception as exc:
            if mode == "semantic":
                raise
            logger.warning("Semantic retrieval failed in hybrid mode; using FTS5 keyword hits: %s", exc)
            semantic_hits = []

    if mode in ("hybrid", "keyword"):
        keyword_hits = keyword_search(
            query=cleaned_query,
            top_k=kw_k,
            category=category,
            source_type=source_type,
            start_date=start_date,
            end_date=end_date,
            db_path=db_path,
        )

    fused = reciprocal_rank_fusion(
        semantic_hits=semantic_hits,
        keyword_hits=keyword_hits,
        rrf_k=rrf_k,
        semantic_weight=semantic_weight if mode != "keyword" else 0.0,
        keyword_weight=keyword_weight if mode != "semantic" else 0.0,
    )
    if not fused:
        return []

    candidate_ids = [item["memory_id"] for item in fused[: pool_k * 2]]
    memories_by_id = get_memories_by_ids(candidate_ids, db_path=db_path)

    candidates: list[dict[str, Any]] = []
    for item in fused:
        memory = memories_by_id.get(item["memory_id"])
        if memory is None:
            continue

        mem_date_str = memory.created_at[:10]
        if start_date is not None and mem_date_str < start_date.isoformat():
            continue
        if end_date is not None and mem_date_str > end_date.isoformat():
            continue

        candidates.append(
            {
                "memory": memory,
                "rrf_score": item["rrf_score"],
                "semantic_score": item["semantic_score"],
                "bm25_score": item["bm25_score"],
                "semantic_rank": item["semantic_rank"],
                "keyword_rank": item["keyword_rank"],
                "retrieval_sources": item["retrieval_sources"],
                "matched_text": item["matched_text"],
                "rerank_score": None,
                "reranked": False,
            }
        )
        if len(candidates) >= pool_k:
            break

    if not candidates:
        return []

    if should_rerank:
        return rerank_candidates(
            query=cleaned_query,
            candidates=candidates,
            top_k=resolved_top_k,
            threshold=rerank_threshold,
            apply_threshold=apply_rerank_threshold,
            batch_size=rerank_batch_size,
            reranker_model=reranker_model,
            fallback_on_error=True,
        )

    return candidates[:resolved_top_k]
