"""Multi-hop memory reasoning across relationships, entities, tags, and timeline events (Phase 8 Update 2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from database.db import get_connection
from database.models import Memory
from services.connection_service import get_related_memories
from services.memory_service import get_memories_by_ids
from services.smart_memory_service import flatten_entities
from services.timeline_service import get_timeline_events_for_memory
from utils import config
from utils.helpers import clean_whitespace

_BRIDGE_STOPWORDS: frozenset[str] = frozenset(
    {
        "important information",
        "daily tasks",
        "education",
        "career",
        "personal",
        "general",
        "note",
        "notes",
        "memory",
        "memories",
    }
)

_MULTIHOP_CUES: tuple[str, ...] = (
    "recommended by",
    "using the",
    "based on",
    "built from",
    "learned after",
    "after completing",
    "before starting",
    "which project",
    "what project",
    "which course",
    "what course",
    "who recommended",
    "connected to",
    "related to",
    "that technology",
    "that course",
    "using that",
    "everything related",
)


@dataclass
class ReasoningHop:
    """One verified factual traversal step between two saved memories."""

    from_memory_id: int
    to_memory_id: int
    from_title: str
    to_title: str
    evidence_type: str  # 'direct_relationship' | 'low_confidence_relationship' | 'shared_entity' | 'timeline_entity'
    bridge_label: str
    explanation: str
    confidence: float


@dataclass
class MultiHopResult:
    """Expanded memory candidates and verifiable multi-hop reasoning traces."""

    candidates: list[dict[str, Any]] = field(default_factory=list)
    hops: list[ReasoningHop] = field(default_factory=list)
    reasoning_chains: list[str] = field(default_factory=list)
    partial_gaps: list[str] = field(default_factory=list)
    used_multihop: bool = False


def needs_multihop_reasoning(query: str) -> bool:
    """Detect whether a question benefits from multi-hop entity/relationship traversal."""
    lowered = " ".join((query or "").lower().split())
    if not lowered:
        return False
    if any(cue in lowered for cue in _MULTIHOP_CUES):
        return True
    # Two or more relational nouns in one question (e.g., course + project, person + project)
    facets = sum(
        1
        for group in (
            ("course", "courses", "class", "book"),
            ("project", "projects", "built", "build", "app", "system"),
            ("recommended", "suggested", "friend", "mentor", "teacher"),
            ("learned", "studied", "after", "before", "then"),
        )
        if any(re.search(rf"\b{tok}\b", lowered) for tok in group)
    )
    return facets >= 2


def _extract_bridge_terms(memory: Memory, db_path: Path | None = None) -> list[str]:
    """Extract specific bridge entity strings from a memory and its timeline events."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = " ".join(clean_whitespace(raw).split())
        low = cleaned.lower()
        if not cleaned or len(cleaned) < 2 or low in _BRIDGE_STOPWORDS or low in seen:
            return
        seen.add(low)
        terms.append(cleaned)

    # Structured entities first (highest specificity)
    for etype in ("courses", "projects", "people", "technologies", "organizations", "places"):
        for val in (memory.entities or {}).get(etype, []):
            _add(val)

    if memory.person:
        for person_part in memory.person.split(","):
            _add(person_part)

    # Linked timeline entities
    for ev in get_timeline_events_for_memory(memory.id, db_path=db_path):
        for ent in ev.entities:
            _add(ent)

    # Fallback: concise non-generic tags if structured entities are sparse
    for tag in memory.tags:
        if len(tag) >= 3:
            _add(tag)

    return terms[:12]


def _find_memories_sharing_bridge(
    source_memory: Memory,
    bridge_terms: list[str],
    exclude_ids: set[int],
    db_path: Path | None = None,
) -> list[tuple[int, str, float]]:
    """Find saved memories sharing explicit entity, person, or tag bridges in SQLite."""
    if not bridge_terms:
        return []

    lowered_terms = [t.lower() for t in bridge_terms]
    placeholders = ",".join("?" for _ in lowered_terms)
    matched_scores: dict[int, tuple[list[str], float]] = {}

    with get_connection(db_path) as conn:
        # 1. Exact/case-insensitive match in memory_entities
        ent_rows = conn.execute(
            f"""
            SELECT memory_id, entity_value
            FROM memory_entities
            WHERE lower(entity_value) IN ({placeholders})
              AND memory_id != ?
            """,
            [*lowered_terms, source_memory.id],
        ).fetchall()
        for row in ent_rows:
            mid = int(row["memory_id"])
            if mid in exclude_ids:
                continue
            bridges, score = matched_scores.setdefault(mid, ([], 0.0))
            val = str(row["entity_value"])
            if val not in bridges:
                bridges.append(val)
            matched_scores[mid] = (bridges, min(0.95, score + 0.42))

        # 2. Match in memories.person
        person_rows = conn.execute(
            "SELECT id, person FROM memories WHERE id != ? AND trim(person) != ''",
            (source_memory.id,),
        ).fetchall()
        for row in person_rows:
            mid = int(row["id"])
            if mid in exclude_ids:
                continue
            mem_people = {p.strip().lower(): p.strip() for p in str(row["person"]).split(",") if p.strip()}
            for term, low in zip(bridge_terms, lowered_terms):
                if low in mem_people:
                    bridges, score = matched_scores.setdefault(mid, ([], 0.0))
                    if term not in bridges:
                        bridges.append(term)
                    matched_scores[mid] = (bridges, min(0.92, score + 0.40))

        # 3. Match in memory_tags (weaker unless entity overlaps too; require multi-tag or specific tag >= 4 chars)
        tag_rows = conn.execute(
            f"""
            SELECT mt.memory_id, t.tag_name
            FROM memory_tags mt
            JOIN tags t ON t.id = mt.tag_id
            WHERE lower(t.tag_name) IN ({placeholders})
              AND mt.memory_id != ?
            """,
            [*lowered_terms, source_memory.id],
        ).fetchall()
        for row in tag_rows:
            mid = int(row["memory_id"])
            if mid in exclude_ids:
                continue
            tag_val = str(row["tag_name"])
            if len(tag_val) < 4:
                continue
            bridges, score = matched_scores.setdefault(mid, ([], 0.0))
            if tag_val not in bridges:
                bridges.append(tag_val)
            matched_scores[mid] = (bridges, min(0.82, score + 0.28))

        # 4. Also check where one memory's specific title/entity string (len >= 5) appears in another memory's body
        # (handles memories saved with auto_enrich=False cleanly!)
        specific_terms = [t for t in bridge_terms if len(t) >= 4][:6]
        if specific_terms:
            all_rows = conn.execute(
                "SELECT id, title, original_content, extracted_text FROM memories WHERE id != ?",
                (source_memory.id,),
            ).fetchall()
            for row in all_rows:
                mid = int(row["id"])
                if mid in exclude_ids:
                    continue
                body = f"{row['title']} {row['extracted_text']} {row['original_content']}".lower()
                for term in specific_terms:
                    if re.search(rf"\b{re.escape(term.lower())}\b", body):
                        bridges, score = matched_scores.setdefault(mid, ([], 0.0))
                        if term not in bridges:
                            bridges.append(term)
                        matched_scores[mid] = (bridges, min(0.88, score + 0.35))

    ranked = sorted(
        (
            (mid, ", ".join(bridges[:3]), round(score, 3))
            for mid, (bridges, score) in matched_scores.items()
            if score >= 0.32
        ),
        key=lambda item: (-item[2], item[0]),
    )
    return ranked[:6]


def _detect_partial_gaps(query: str, memories: list[Memory]) -> list[str]:
    """Identify requested query elements (project, course, person, explicit year) not found in memories."""
    lowered_q = " ".join((query or "").lower().split())
    if not lowered_q or not memories:
        return []

    combined_text = " ".join(
        f"{m.title} {m.summary} {m.extracted_text or m.original_content} {m.person} "
        f"{' '.join(m.tags)} {' '.join(flatten_entities(m.entities))}"
        for m in memories
    ).lower()

    gaps: list[str] = []
    if any(re.search(rf"\b{w}\b", lowered_q) for w in ("project", "projects", "built")):
        has_project = any((m.entities or {}).get("projects") for m in memories) or any(
            w in combined_text for w in ("project", "built", "system", "app", "api", "dashboard")
        )
        if not has_project:
            gaps.append("No saved memory explicitly confirms a built project matching this chain.")

    if any(re.search(rf"\b{w}\b", lowered_q) for w in ("course", "courses")):
        has_course = any((m.entities or {}).get("courses") for m in memories) or any(
            w in combined_text for w in ("course", "class", "bootcamp", "udemy", "coursera", "lesson")
        )
        if not has_course:
            gaps.append("No saved memory explicitly names a specific course for this question.")

    for year_match in re.findall(r"\b(19\d{2}|20\d{2})\b", lowered_q):
        if year_match not in combined_text:
            gaps.append(f"No saved memory in the retrieved chain explicitly confirms the year {year_match}.")

    return gaps


def retrieve_multihop_evidence(
    query: str,
    seed_candidates: list[dict[str, Any]],
    *,
    max_hops: int | None = None,
    max_memories: int | None = None,
    db_path: Path | None = None,
) -> MultiHopResult:
    """Expand seed memories along verified relationships and shared entities up to max_hops."""
    if not seed_candidates:
        return MultiHopResult()

    resolved_max_hops = max(
        1, min(5, int(max_hops if max_hops is not None else config.REASONING_MAX_HOPS))
    )
    resolved_max_mems = max(
        2,
        int(max_memories if max_memories is not None else config.REASONING_MAX_MEMORIES),
    )

    candidate_by_id: dict[int, dict[str, Any]] = {}
    ordered_ids: list[int] = []
    for item in seed_candidates:
        mem: Memory = item["memory"]
        entry = dict(item)
        entry["retrieval_sources"] = list(item.get("retrieval_sources") or [])
        entry.setdefault("_hop_depth", 0)
        entry.setdefault("_evidence_kind", "direct")
        candidate_by_id[mem.id] = entry
        ordered_ids.append(mem.id)

    if not config.REASONING_ENABLED:
        return MultiHopResult(candidates=[candidate_by_id[mid] for mid in ordered_ids])

    hops: list[ReasoningHop] = []
    chains: list[str] = []
    frontier: list[tuple[Memory, int, str]] = [
        (candidate_by_id[mid]["memory"], 0, f"#{mid} {candidate_by_id[mid]['memory'].title}")
        for mid in ordered_ids[:4]
    ]

    low_conf_cutoff = float(config.EVIDENCE_LOW_CONFIDENCE_THRESHOLD)

    while frontier and len(candidate_by_id) < resolved_max_mems:
        current_mem, depth, path_label = frontier.pop(0)
        if depth >= resolved_max_hops:
            continue

        # Collect candidate edges: explicit saved relationships first, then shared bridge entities
        next_hops: list[tuple[int, str, str, str, float]] = []

        for rel_item in get_related_memories(current_mem.id, db_path=db_path):
            rel_mem: Memory = rel_item["related_memory"]
            if rel_mem.id in candidate_by_id:
                continue
            conf = float(rel_item["confidence"])
            ev_kind = (
                "direct_relationship"
                if conf >= low_conf_cutoff
                else "low_confidence_relationship"
            )
            next_hops.append(
                (
                    rel_mem.id,
                    ev_kind,
                    rel_item["relationship_type"],
                    rel_item["explanation"],
                    conf,
                )
            )

        bridge_terms = _extract_bridge_terms(current_mem, db_path=db_path)
        for target_id, bridge_lbl, bridge_conf in _find_memories_sharing_bridge(
            current_mem,
            bridge_terms=bridge_terms,
            exclude_ids=set(candidate_by_id.keys()),
            db_path=db_path,
        ):
            next_hops.append(
                (
                    target_id,
                    "shared_entity",
                    bridge_lbl,
                    f"Shared factual bridge ({bridge_lbl}) linking Memory #{current_mem.id} and Memory #{target_id}.",
                    bridge_conf,
                )
            )

        if not next_hops:
            continue

        target_map = get_memories_by_ids([h[0] for h in next_hops], db_path=db_path)
        for target_id, ev_kind, bridge_lbl, exp, conf in next_hops:
            if len(candidate_by_id) >= resolved_max_mems:
                break
            if target_id in candidate_by_id:
                continue
            target_mem = target_map.get(target_id)
            if target_mem is None:
                continue

            hop_obj = ReasoningHop(
                from_memory_id=current_mem.id,
                to_memory_id=target_mem.id,
                from_title=current_mem.title,
                to_title=target_mem.title,
                evidence_type=ev_kind,
                bridge_label=bridge_lbl,
                explanation=exp,
                confidence=round(float(conf), 3),
            )
            hops.append(hop_obj)

            new_path = f"{path_label} --[{bridge_lbl}]--> #{target_mem.id} {target_mem.title}"
            chains.append(new_path)

            candidate_by_id[target_mem.id] = {
                "memory": target_mem,
                "rrf_score": None,
                "semantic_score": None,
                "bm25_score": None,
                "retrieval_sources": ["multihop", ev_kind],
                "rerank_score": None,
                "reranked": False,
                "matched_text": exp,
                "_hop_depth": depth + 1,
                "_evidence_kind": ev_kind,
                "_hop_confidence": round(float(conf), 3),
                "_hop_explanation": exp,
            }
            ordered_ids.append(target_mem.id)
            frontier.append((target_mem, depth + 1, new_path))

    all_mems = [candidate_by_id[mid]["memory"] for mid in ordered_ids]
    partial_gaps = _detect_partial_gaps(query, all_mems) if hops or needs_multihop_reasoning(query) else []

    return MultiHopResult(
        candidates=[candidate_by_id[mid] for mid in ordered_ids],
        hops=hops,
        reasoning_chains=chains,
        partial_gaps=partial_gaps,
        used_multihop=bool(hops),
    )
