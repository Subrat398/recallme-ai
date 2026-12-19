"""Smart Memory Retrieval combining multi-query hybrid search, reranking, timeline, and multi-hop (Phase 8 Update 5)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from database.db import get_connection
from database.models import Memory, TimelineEvent
from services.evidence_service import EvidenceAssessment, assess_evidence
from services.memory_service import get_memories_by_ids
from services.reasoning_service import (
    MultiHopResult,
    needs_multihop_reasoning,
    retrieve_multihop_evidence,
)
from services.search_service import hybrid_search
from services.timeline_service import (
    _event_sort_key,
    format_event_date_label,
    get_timeline_events_for_memory,
    is_temporal_or_history_question,
    search_timeline_events,
)
from utils import config
from utils.helpers import clean_whitespace

_SUBQUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
        "was", "were", "is", "are", "did", "do", "does", "have", "had", "has",
        "that", "this", "these", "those", "there", "the", "a", "an", "and", "or",
        "in", "on", "at", "to", "from", "of", "for", "with", "by", "about",
        "i", "me", "my", "mine", "you", "your", "show", "tell", "give", "find",
        "everything", "all", "related", "mentioned", "earlier", "using", "built",
        "build", "learn", "learned", "completing", "complete", "started", "name",
        "recommended", "person", "technology", "course", "project", "career",
        "last", "month", "year", "week", "after", "before",
    }
)


def is_broad_entity_recall(query: str) -> str | None:
    """Extract target term if user asks 'everything related to X' or 'all memories about X'."""
    cleaned = " ".join((query or "").strip().split())
    m = re.search(
        r"\b(?:everything|all\s+(?:notes|memories|info|information))\s+"
        r"(?:related\s+to|about|on|for)\s+([A-Za-z0-9_+#.\- ]{2,48})",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    target = m.group(1).strip(" ?!.")
    return target if len(target) >= 2 else None


def generate_retrieval_subqueries(
    query: str,
    *,
    max_subqueries: int | None = None,
) -> list[str]:
    """Generate clean, deduplicated retrieval sub-queries for compound or relational questions."""
    cleaned = clean_whitespace(query)
    if not cleaned:
        return []

    cap = max(1, int(max_subqueries if max_subqueries is not None else config.MULTIHOP_MAX_SUBQUERIES))
    subqueries: list[str] = [cleaned]
    seen_lower: set[str] = {cleaned.lower()}

    def _add(cand: str) -> None:
        c = " ".join(cand.split()).strip(" ?!.,")
        if len(c) >= 2 and c.lower() not in seen_lower and len(subqueries) < cap:
            seen_lower.add(c.lower())
            subqueries.append(c)

    broad_target = is_broad_entity_recall(cleaned)
    if broad_target:
        _add(broad_target)

    # Multi-clause / multi-hop splits (e.g. "using the course recommended by Rahul")
    if needs_multihop_reasoning(cleaned) or " and " in cleaned.lower():
        # Proper nouns (capitalized entities inside sentence)
        proper_tokens = re.findall(r"\b[A-Z][a-zA-Z0-9_+#.-]{2,}\b", cleaned)
        for tok in proper_tokens:
            if tok.lower() not in _SUBQUERY_STOPWORDS:
                _add(tok)

        # Meaningful keyword bundle
        tokens = [
            t.strip(".,?!'\"")
            for t in cleaned.split()
            if len(t.strip(".,?!'\"")) >= 3 and t.strip(".,?!'\"").lower() not in _SUBQUERY_STOPWORDS
        ]
        if len(tokens) >= 2:
            _add(" ".join(tokens[:4]))

    return subqueries[:cap]


def _search_entities_and_tags_exact(
    target_term: str,
    *,
    limit: int = 10,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Direct SQLite lookup for broad entity recall ('Show me everything related to X')."""
    term = clean_whitespace(target_term)
    if not term:
        return []
    like_term = f"%{term}%"
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT m.id
            FROM memories m
            LEFT JOIN memory_tags mt ON mt.memory_id = m.id
            LEFT JOIN tags t ON t.id = mt.tag_id
            LEFT JOIN memory_entities me ON me.memory_id = m.id
            WHERE m.title LIKE ?
               OR m.summary LIKE ?
               OR m.original_content LIKE ?
               OR m.extracted_text LIKE ?
               OR m.person LIKE ?
               OR t.tag_name LIKE ?
               OR me.entity_value LIKE ?
            ORDER BY m.created_at DESC, m.id DESC
            LIMIT ?
            """,
            (like_term, like_term, like_term, like_term, like_term, like_term, like_term, max(1, int(limit))),
        ).fetchall()

    ids = [int(r["id"]) for r in rows]
    mem_map = get_memories_by_ids(ids, db_path=db_path)
    out: list[dict[str, Any]] = []
    for mid in ids:
        mem = mem_map.get(mid)
        if mem is not None:
            out.append(
                {
                    "memory": mem,
                    "rrf_score": None,
                    "semantic_score": None,
                    "bm25_score": None,
                    "retrieval_sources": ["entity_recall"],
                    "rerank_score": None,
                    "reranked": False,
                    "matched_text": mem.summary or mem.original_content[:240],
                }
            )
    return out


def _merge_candidate(
    combined: dict[int, dict[str, Any]],
    entry: dict[str, Any],
) -> None:
    """Merge a retrieval candidate cleanly by memory_id without losing best scores or sources."""
    mem: Memory = entry["memory"]
    existing = combined.get(mem.id)
    if existing is None:
        cloned = dict(entry)
        cloned["retrieval_sources"] = list(dict.fromkeys(entry.get("retrieval_sources") or []))
        combined[mem.id] = cloned
        return

    for src in entry.get("retrieval_sources") or []:
        if src not in existing["retrieval_sources"]:
            existing["retrieval_sources"].append(src)

    if entry.get("semantic_score") is not None:
        cur_sem = existing.get("semantic_score")
        if cur_sem is None or float(entry["semantic_score"]) > float(cur_sem):
            existing["semantic_score"] = float(entry["semantic_score"])

    if entry.get("rrf_score") is not None:
        cur_rrf = existing.get("rrf_score")
        if cur_rrf is None or float(entry["rrf_score"]) > float(cur_rrf):
            existing["rrf_score"] = float(entry["rrf_score"])

    if entry.get("rerank_score") is not None:
        cur_rr = existing.get("rerank_score")
        if cur_rr is None or float(entry["rerank_score"]) > float(cur_rr):
            existing["rerank_score"] = float(entry["rerank_score"])
            existing["reranked"] = bool(entry.get("reranked", False))

    if not existing.get("matched_text") and entry.get("matched_text"):
        existing["matched_text"] = entry["matched_text"]


def smart_retrieve(
    *,
    query: str,
    top_k: int | None = None,
    min_semantic_score: float = 0.25,
    semantic_top_k: int | None = None,
    keyword_top_k: int | None = None,
    rrf_k: int | None = None,
    rerank: bool | None = None,
    candidate_top_k: int | None = None,
    rerank_threshold: float | None = None,
    reranker_model: Any | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    enable_multihop: bool | None = None,
    max_hops: int | None = None,
) -> dict[str, Any]:
    """Run unified Smart Retrieval: multi-query hybrid search, timeline, multi-hop, and evidence check."""
    cleaned_q = clean_whitespace(query)
    if not cleaned_q:
        return {
            "candidates": [],
            "events_by_memory_id": {},
            "multihop": MultiHopResult(),
            "evidence": EvidenceAssessment(evidence_level="None"),
            "subqueries": [],
        }

    resolved_top_k = max(
        1, int(top_k if top_k is not None else config.RERANKER_FINAL_TOP_K)
    )
    subqueries = generate_retrieval_subqueries(cleaned_q)
    broad_target = is_broad_entity_recall(cleaned_q)
    use_multihop = (
        config.REASONING_ENABLED if enable_multihop is None else bool(enable_multihop)
    )
    is_history = is_temporal_or_history_question(cleaned_q)
    want_multihop = use_multihop and needs_multihop_reasoning(cleaned_q)

    combined_by_id: dict[int, dict[str, Any]] = {}

    # 1. Primary + targeted subquery hybrid retrieval (always respects reranker threshold)
    search_queries = subqueries if (want_multihop or broad_target or len(subqueries) > 1) else [cleaned_q]
    for idx, sub_q in enumerate(search_queries):
        # Skip secondary searches once we already have a strong pool on single-fact questions
        if idx > 0 and not want_multihop and not broad_target and len(combined_by_id) >= resolved_top_k:
            break
        hits = hybrid_search(
            query=sub_q,
            top_k=resolved_top_k,
            semantic_top_k=semantic_top_k,
            keyword_top_k=keyword_top_k,
            min_semantic_score=min_semantic_score,
            rrf_k=rrf_k,
            rerank=rerank,
            candidate_top_k=candidate_top_k,
            rerank_threshold=rerank_threshold,
            apply_rerank_threshold=True,
            reranker_model=reranker_model,
            db_path=db_path,
            chroma_dir=chroma_dir,
        )
        for hit in hits:
            _merge_candidate(combined_by_id, hit)

    # 2. Broad entity recall ("Show me everything related to Python")
    if broad_target:
        for hit in _search_entities_and_tags_exact(
            broad_target, limit=max(resolved_top_k * 2, 10), db_path=db_path
        ):
            _merge_candidate(combined_by_id, hit)

    # 3. Timeline search integration
    if not combined_by_id or is_history or want_multihop:
        timeline_hits = search_timeline_events(
            query=cleaned_q,
            db_path=db_path,
            limit=max(resolved_top_k, 8),
        )
        for tl_item in timeline_hits:
            tl_mem: Memory = tl_item["memory"]
            tl_ev: TimelineEvent = tl_item["event"]
            tl_snippet = (
                f"{tl_ev.event_title} ({format_event_date_label(tl_ev.event_date, tl_ev.date_precision)}): "
                f"{tl_ev.event_description or tl_mem.summary or tl_mem.original_content}"
            )
            _merge_candidate(
                combined_by_id,
                {
                    "memory": tl_mem,
                    "semantic_score": None,
                    "rrf_score": None,
                    "retrieval_sources": ["timeline"],
                    "rerank_score": None,
                    "reranked": False,
                    "matched_text": tl_snippet,
                },
            )

    seed_candidates = list(combined_by_id.values())
    if not seed_candidates:
        return {
            "candidates": [],
            "events_by_memory_id": {},
            "multihop": MultiHopResult(),
            "evidence": assess_evidence(query=cleaned_q, candidates=[]),
            "subqueries": subqueries,
        }

    # 4. Multi-hop reasoning expansion across relationships and shared entity bridges
    multihop_res = MultiHopResult(candidates=seed_candidates)
    if want_multihop:
        multihop_res = retrieve_multihop_evidence(
            query=cleaned_q,
            seed_candidates=seed_candidates,
            max_hops=max_hops,
            max_memories=max(resolved_top_k, config.REASONING_MAX_MEMORIES),
            db_path=db_path,
        )
        candidates = multihop_res.candidates
    else:
        candidates = seed_candidates

    # 5. Hydrate timeline events for all selected candidates
    events_by_mem_id: dict[int, list[TimelineEvent]] = {}
    for entry in candidates:
        mid = entry["memory"].id
        events_by_mem_id[mid] = get_timeline_events_for_memory(mid, db_path=db_path)

    # 6. Chronological ordering when temporal/history question
    if is_history:
        def _chron_key(entry: dict[str, Any]) -> tuple[Any, ...]:
            m_obj: Memory = entry["memory"]
            evs = events_by_mem_id.get(m_obj.id) or []
            if evs:
                return _event_sort_key(evs[0], memory_created=m_obj.created_at, sort_order="oldest")
            return (1, 0, 0, 0, m_obj.created_at, m_obj.id)

        candidates.sort(key=_chron_key)

    max_return = max(
        resolved_top_k,
        len(candidates) if (want_multihop or broad_target) else resolved_top_k,
    )
    candidates = candidates[: min(max_return, max(resolved_top_k, config.REASONING_MAX_MEMORIES))]

    evidence = assess_evidence(
        query=cleaned_q,
        candidates=candidates,
        events_by_memory_id=events_by_mem_id,
        multihop_result=multihop_res if multihop_res.used_multihop or want_multihop else None,
    )

    return {
        "candidates": candidates,
        "events_by_memory_id": events_by_mem_id,
        "multihop": multihop_res,
        "evidence": evidence,
        "subqueries": subqueries,
    }
