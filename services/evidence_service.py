"""Evidence & Factual Confidence assessment separating retrieval scores from factual support (Phase 8 Update 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from database.models import Memory, TimelineEvent
from services.reasoning_service import MultiHopResult, ReasoningHop
from services.smart_memory_service import flatten_entities
from services.timeline_service import format_event_date_label
from utils import config


@dataclass
class EvidenceClaim:
    """Maps a factual claim or gap strictly to its supporting saved memory IDs."""

    claim_kind: str  # 'direct_memory' | 'timeline_event' | 'verified_relationship' | 'low_confidence_inference' | 'unsupported_gap'
    summary: str
    source_memory_ids: list[int] = field(default_factory=list)
    source_titles: list[str] = field(default_factory=list)
    is_direct: bool = True
    confidence: float | None = None


@dataclass
class EvidenceAssessment:
    """Structured evidence breakdown (kept strictly distinct from semantic/RRF/rerank metrics)."""

    evidence_level: str = "None"  # 'High' | 'Moderate' | 'Partial' | 'Low' | 'None'
    direct_memory_ids: list[int] = field(default_factory=list)
    inferred_links: list[dict[str, Any]] = field(default_factory=list)
    claims: list[EvidenceClaim] = field(default_factory=list)
    incomplete_notes: list[str] = field(default_factory=list)
    reasoning_chains: list[str] = field(default_factory=list)
    has_low_confidence_inference: bool = False
    guidance_text: str = ""


def _query_terms(query: str) -> set[str]:
    """Extract lowercase query tokens (>= 3 chars) for direct textual support checks."""
    return set(re.findall(r"[a-z0-9]{3,}", (query or "").lower()))


def _memory_has_direct_support(query_terms: set[str], memory: Memory) -> bool:
    """Return True if a memory directly contains specific query evidence in its text/entities."""
    if not query_terms:
        return True
    haystack = " ".join(
        [
            memory.title,
            memory.summary,
            memory.extracted_text or memory.original_content,
            memory.person,
            " ".join(memory.tags),
            " ".join(flatten_entities(memory.entities)),
        ]
    ).lower()
    return any(tok in haystack for tok in query_terms)


def assess_evidence(
    *,
    query: str,
    candidates: list[dict[str, Any]],
    events_by_memory_id: dict[int, list[TimelineEvent]] | None = None,
    multihop_result: MultiHopResult | None = None,
) -> EvidenceAssessment:
    """Evaluate direct vs inferred vs incomplete factual support across retrieved candidates."""
    if not candidates:
        return EvidenceAssessment(
            evidence_level="None",
            incomplete_notes=["No saved memories matched the question."],
        )

    low_conf_cutoff = float(config.EVIDENCE_LOW_CONFIDENCE_THRESHOLD)
    q_terms = _query_terms(query)
    events_map = events_by_memory_id or {}

    direct_ids: list[int] = []
    inferred_links: list[dict[str, Any]] = []
    claims: list[EvidenceClaim] = []
    incomplete_notes: list[str] = []
    has_low_conf = False

    # Inspect each retrieved candidate
    for item in candidates:
        mem: Memory = item["memory"]
        ev_kind = str(item.get("_evidence_kind") or "direct")
        ret_sources = list(item.get("retrieval_sources") or [])
        hop_depth = int(item.get("_hop_depth") or 0)

        is_low_rel = ev_kind == "low_confidence_relationship" or (
            item.get("_hop_confidence") is not None
            and float(item["_hop_confidence"]) < low_conf_cutoff
            and ev_kind in {"direct_relationship", "low_confidence_relationship"}
        )

        if hop_depth == 0 or _memory_has_direct_support(q_terms, mem) or "timeline" in ret_sources:
            if mem.id not in direct_ids:
                direct_ids.append(mem.id)
            claims.append(
                EvidenceClaim(
                    claim_kind="direct_memory",
                    summary=mem.summary or f"Memory #{mem.id}: {mem.title}",
                    source_memory_ids=[mem.id],
                    source_titles=[mem.title],
                    is_direct=True,
                    confidence=None,
                )
            )
        else:
            claims.append(
                EvidenceClaim(
                    claim_kind="low_confidence_inference" if is_low_rel else "verified_relationship",
                    summary=str(item.get("_hop_explanation") or mem.summary or mem.title),
                    source_memory_ids=[mem.id],
                    source_titles=[mem.title],
                    is_direct=False,
                    confidence=(
                        float(item["_hop_confidence"])
                        if item.get("_hop_confidence") is not None
                        else None
                    ),
                )
            )

        for ev in events_map.get(mem.id, []):
            date_lbl = format_event_date_label(ev.event_date, ev.date_precision)
            claims.append(
                EvidenceClaim(
                    claim_kind="timeline_event",
                    summary=f"{ev.event_title} ({date_lbl})",
                    source_memory_ids=[mem.id],
                    source_titles=[mem.title],
                    is_direct=True,
                )
            )

    # Inspect multi-hop relational hops explicitly
    if multihop_result is not None:
        for hop in multihop_result.hops:
            is_low = hop.evidence_type == "low_confidence_relationship" or (
                hop.confidence < low_conf_cutoff and "relationship" in hop.evidence_type
            )
            if is_low:
                has_low_conf = True
                incomplete_notes.append(
                    f"Connection '{hop.bridge_label}' between #{hop.from_memory_id} ({hop.from_title}) "
                    f"and #{hop.to_memory_id} ({hop.to_title}) has low relationship confidence "
                    f"({round(hop.confidence * 100)}%) and cannot be stated as a confirmed fact."
                )
            inferred_links.append(
                {
                    "from_memory_id": hop.from_memory_id,
                    "to_memory_id": hop.to_memory_id,
                    "from_title": hop.from_title,
                    "to_title": hop.to_title,
                    "bridge_label": hop.bridge_label,
                    "evidence_type": hop.evidence_type,
                    "explanation": hop.explanation,
                    "confidence": hop.confidence,
                    "is_low_confidence": is_low,
                }
            )

        for gap in multihop_result.partial_gaps:
            if gap not in incomplete_notes:
                incomplete_notes.append(gap)
                claims.append(
                    EvidenceClaim(
                        claim_kind="unsupported_gap",
                        summary=gap,
                        source_memory_ids=[],
                        source_titles=[],
                        is_direct=False,
                    )
                )

    # Determine overall factual evidence level cleanly
    strong_inferred = [lnk for lnk in inferred_links if not lnk["is_low_confidence"]]
    if not direct_ids and has_low_conf:
        evidence_level = "Low"
    elif incomplete_notes or (has_low_conf and direct_ids):
        evidence_level = "Partial"
    elif len(direct_ids) >= 2 or (len(direct_ids) == 1 and strong_inferred):
        evidence_level = "High"
    elif len(direct_ids) == 1:
        evidence_level = "Moderate"
    elif strong_inferred:
        evidence_level = "Moderate"
    else:
        evidence_level = "Low"

    # Build concise evidence guidance block for Gemini
    guidance_lines: list[str] = [
        f"Evidence Support Level: {evidence_level} (factual source check — separate from retrieval score).",
        f"Direct Supporting Memory IDs: {direct_ids if direct_ids else 'None'}",
    ]
    if multihop_result and multihop_result.reasoning_chains:
        guidance_lines.append("Verified Multi-Hop Chains:")
        for ch in multihop_result.reasoning_chains[:5]:
            guidance_lines.append(f"  - {ch}")
    if inferred_links:
        guidance_lines.append("Inferred / Linked Connections:")
        for lnk in inferred_links[:6]:
            tag = "LOW-CONFIDENCE INFERENCE" if lnk["is_low_confidence"] else "Verified Link"
            guidance_lines.append(
                f"  - [{tag} • {round(lnk['confidence'] * 100)}%] #{lnk['from_memory_id']} -> #{lnk['to_memory_id']} "
                f"({lnk['bridge_label']}): {lnk['explanation']}"
            )
    if incomplete_notes:
        guidance_lines.append("Unconfirmed / Incomplete Information (MUST acknowledge clearly if asked):")
        for note in incomplete_notes:
            guidance_lines.append(f"  - {note}")

    return EvidenceAssessment(
        evidence_level=evidence_level,
        direct_memory_ids=direct_ids,
        inferred_links=inferred_links,
        claims=claims,
        incomplete_notes=incomplete_notes,
        reasoning_chains=list(multihop_result.reasoning_chains) if multihop_result else [],
        has_low_confidence_inference=has_low_conf,
        guidance_text="\n".join(guidance_lines),
    )


def enforce_incomplete_disclosure(
    answer: str,
    assessment: EvidenceAssessment,
    *,
    no_memory_response: str,
) -> str:
    """Append transparent disclosure when the answer leaves partial gaps or low-confidence links unmentioned."""
    cleaned = (answer or "").strip()
    if not cleaned or cleaned == no_memory_response:
        return cleaned

    if not assessment.incomplete_notes:
        return cleaned

    lowered = cleaned.lower()
    disclosed_cues = (
        "could not be established",
        "not explicitly confirmed",
        "no saved memory",
        "incomplete",
        "low confidence",
        "cannot confirm",
        "unclear",
        "not mentioned",
    )
    if any(cue in lowered for cue in disclosed_cues):
        return cleaned

    # Append concise grounded disclosure of unconfirmed parts
    gaps = " ".join(assessment.incomplete_notes[:2])
    return f"{cleaned}\n\nNote on incomplete evidence: {gaps}"
