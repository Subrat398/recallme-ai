"""Retrieval-Augmented Generation (RAG) and chat history service for RecallMe AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from database.db import get_connection
from database.models import ChatMessage, Conversation, Memory, TimelineEvent
from services.connection_service import get_related_memories
from services.evidence_service import EvidenceAssessment, enforce_incomplete_disclosure
from services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
    NO_MEMORY_RESPONSE,
    generate_grounded_answer,
    needs_question_rewrite,
    rewrite_followup_question,
)
from services.memory_service import list_memories
from services.retrieval_service import smart_retrieve
from services.smart_memory_service import flatten_entities
from services.timeline_service import format_event_date_label
from utils import config
from utils.helpers import clean_whitespace, format_timestamp, truncate_text


@dataclass
class SourceReference:
    """Represents a source memory snippet cited alongside a RAG answer."""

    memory_id: int
    title: str
    created_at: str
    created_display: str
    category: str
    person: str
    source_type: str
    score: float | None
    snippet: str
    rrf_score: float | None = None
    retrieval_sources: list[str] = field(default_factory=list)
    rerank_score: float | None = None
    reranked: bool = False
    event_dates: list[str] = field(default_factory=list)
    evidence_type: str = "direct"
    hop_depth: int = 0
    evidence_note: str = ""


@dataclass
class RAGResponse:
    """Structured result returned by the Ask RecallMe AI RAG pipeline."""

    question: str
    answer: str
    sources: list[SourceReference] = field(default_factory=list)
    found: bool = False
    error: str | None = None
    chat_id: int | None = None
    conversation_id: int | None = None
    rewritten_question: str | None = None
    was_rewritten: bool = False
    evidence: EvidenceAssessment | None = None
    reasoning_chains: list[str] = field(default_factory=list)
    followup_suggestions: list[str] = field(default_factory=list)
    related_previews: list[dict[str, Any]] = field(default_factory=list)


def _current_iso_timestamp() -> str:
    """Return the current local date and time in ISO-8601 format."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def create_conversation(
    title: str = "New Chat",
    db_path: Path | None = None,
) -> Conversation:
    """Create a new isolated conversation record in SQLite."""
    cleaned_title = truncate_text(clean_whitespace(title) or "New Chat", max_chars=64)
    now_iso = _current_iso_timestamp()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO conversations (title, created_at, updated_at)
            VALUES (?, ?, ?)
            """,
            (cleaned_title, now_iso, now_iso),
        )
        conv_id = int(cursor.lastrowid)

    return Conversation(
        id=conv_id,
        title=cleaned_title,
        created_at=now_iso,
        updated_at=now_iso,
        message_count=0,
    )


def get_conversation(
    conversation_id: int,
    db_path: Path | None = None,
) -> Conversation | None:
    """Return a single conversation by ID with its message count, or None."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(ch.id) AS message_count
            FROM conversations c
            LEFT JOIN chat_history ch ON ch.conversation_id = c.id
            WHERE c.id = ?
            GROUP BY c.id
            """,
            (int(conversation_id),),
        ).fetchone()
    if row is None:
        return None
    return Conversation(
        id=int(row["id"]),
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        message_count=int(row["message_count"]),
    )


def list_conversations(
    limit: int = 20,
    include_empty: bool = False,
    db_path: Path | None = None,
) -> list[Conversation]:
    """List saved conversations ordered by most recently updated first."""
    having_clause = "" if include_empty else "HAVING COUNT(ch.id) > 0"
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(ch.id) AS message_count
            FROM conversations c
            LEFT JOIN chat_history ch ON ch.conversation_id = c.id
            GROUP BY c.id
            {having_clause}
            ORDER BY c.updated_at DESC, c.id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()

    return [
        Conversation(
            id=int(row["id"]),
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=int(row["message_count"]),
        )
        for row in rows
    ]


def delete_conversation(
    conversation_id: int,
    db_path: Path | None = None,
) -> bool:
    """Delete a conversation and all of its messages via CASCADE."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (int(conversation_id),),
        )
        return int(cursor.rowcount) > 0


def save_chat_message(
    question: str,
    answer: str,
    conversation_id: int | None = None,
    db_path: Path | None = None,
) -> ChatMessage:
    """Persist a question-and-answer pair inside an isolated conversation."""
    cleaned_q = clean_whitespace(question)
    cleaned_a = clean_whitespace(answer)
    if not cleaned_q:
        raise ValueError("Question cannot be empty.")
    if not cleaned_a:
        raise ValueError("Answer cannot be empty.")

    created_at = _current_iso_timestamp()
    with get_connection(db_path) as conn:
        resolved_conv_id = conversation_id
        if resolved_conv_id is None:
            conv_title = truncate_text(cleaned_q, max_chars=48)
            conv_cursor = conn.execute(
                """
                INSERT INTO conversations (title, created_at, updated_at)
                VALUES (?, ?, ?)
                """,
                (conv_title, created_at, created_at),
            )
            resolved_conv_id = int(conv_cursor.lastrowid)
        else:
            existing_conv = conn.execute(
                "SELECT id, title FROM conversations WHERE id = ?",
                (int(resolved_conv_id),),
            ).fetchone()
            if existing_conv is None:
                raise ValueError(f"Conversation #{resolved_conv_id} was not found.")
            new_title = (
                truncate_text(cleaned_q, max_chars=48)
                if existing_conv["title"] == "New Chat"
                else existing_conv["title"]
            )
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, created_at, int(resolved_conv_id)),
            )

        cursor = conn.execute(
            """
            INSERT INTO chat_history (conversation_id, question, answer, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (int(resolved_conv_id), cleaned_q, cleaned_a, created_at),
        )
        chat_id = int(cursor.lastrowid)

    return ChatMessage(
        id=chat_id,
        question=cleaned_q,
        answer=cleaned_a,
        created_at=created_at,
        conversation_id=int(resolved_conv_id),
    )


def list_chat_history(
    limit: int = 50,
    conversation_id: int | None = None,
    db_path: Path | None = None,
) -> list[ChatMessage]:
    """Return recent chat_history records chronologically (scoped to conversation_id if provided)."""
    with get_connection(db_path) as conn:
        if conversation_id is not None:
            rows = conn.execute(
                """
                SELECT id, conversation_id, question, answer, created_at
                FROM chat_history
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(conversation_id), max(1, int(limit))),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, conversation_id, question, answer, created_at
                FROM chat_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()

    messages = [
        ChatMessage(
            id=int(row["id"]),
            conversation_id=(
                int(row["conversation_id"]) if row["conversation_id"] is not None else None
            ),
            question=row["question"],
            answer=row["answer"],
            created_at=row["created_at"],
        )
        for row in reversed(rows)
    ]
    return messages


def clear_chat_history(
    conversation_id: int | None = None,
    db_path: Path | None = None,
) -> int:
    """Delete chat messages (for one conversation or all conversations) and return count removed."""
    with get_connection(db_path) as conn:
        if conversation_id is not None:
            cursor = conn.execute(
                "DELETE FROM chat_history WHERE conversation_id = ?",
                (int(conversation_id),),
            )
            conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (int(conversation_id),),
            )
            return int(cursor.rowcount)

        cursor = conn.execute("DELETE FROM chat_history")
        conn.execute("DELETE FROM conversations")
        return int(cursor.rowcount)


def build_conversation_context(
    history: list[ChatMessage],
    max_turns: int | None = None,
    max_chars: int | None = None,
) -> str:
    """Format bounded recent conversation turns without exceeding character limits."""
    if not history:
        return ""

    resolved_turns = max(
        1, int(max_turns if max_turns is not None else config.CONVERSATION_CONTEXT_TURNS)
    )
    resolved_max_chars = max(
        100,
        int(max_chars if max_chars is not None else config.CONVERSATION_MAX_CONTEXT_LENGTH),
    )

    recent_slice = history[-resolved_turns:]
    selected_blocks: list[str] = []
    used_chars = 0

    # Walk newest -> oldest so freshest context always fits inside resolved_max_chars
    for msg in reversed(recent_slice):
        block = f"User: {msg.question}\nAssistant: {msg.answer}"
        separator_cost = 2 if selected_blocks else 0
        if used_chars + separator_cost + len(block) <= resolved_max_chars:
            selected_blocks.append(block)
            used_chars += separator_cost + len(block)
        elif not selected_blocks:
            selected_blocks.append(truncate_text(block, max_chars=resolved_max_chars))
            break
        else:
            break

    selected_blocks.reverse()
    return "\n\n".join(selected_blocks)


def _format_memory_context(
    memory: Memory,
    matched_snippet: str,
    timeline_events: list[TimelineEvent] | None = None,
) -> str:
    """Format a retrieved Memory object and its timeline events into a grounded context block."""
    lines = [
        f"Memory ID: {memory.id}",
        f"Title: {memory.title}",
        f"Memory Saved Date: {format_timestamp(memory.created_at)} ({memory.created_at[:10]})",
        f"Category: {memory.category}",
        f"Source Type: {memory.source_type}",
    ]
    if memory.person:
        lines.append(f"Associated People: {memory.person}")
    if memory.tags:
        lines.append(f"Tags: {', '.join(memory.tags)}")
    if memory.entities:
        flat_ent = ", ".join(
            f"{etype}: {', '.join(vals)}"
            for etype, vals in memory.entities.items()
            if vals
        )
        if flat_ent:
            lines.append(f"Extracted Entities: {flat_ent}")
    if memory.summary:
        lines.append(f"Summary: {memory.summary}")

    if timeline_events:
        lines.append("Linked Timeline Events:")
        for ev in timeline_events:
            date_lbl = format_event_date_label(ev.event_date, ev.date_precision)
            ent_str = f" | Entities: {', '.join(ev.entities)}" if ev.entities else ""
            desc_str = f" — {ev.event_description}" if ev.event_description else ""
            lines.append(
                f"  - [{ev.event_category}] {ev.event_title} | Event Date: {date_lbl}{ent_str}{desc_str}"
            )

    full_text = memory.extracted_text or memory.original_content
    lines.append(f"Full Memory Content: {full_text}")
    if matched_snippet and matched_snippet not in full_text:
        lines.append(f"Matched Excerpt: {matched_snippet}")

    return "\n".join(lines)


def _build_source_reference(
    memory: Memory,
    semantic_score: float | None,
    rrf_score: float | None,
    retrieval_sources: list[str],
    matched_text: str,
    rerank_score: float | None = None,
    reranked: bool = False,
    timeline_events: list[TimelineEvent] | None = None,
    evidence_type: str = "direct",
    hop_depth: int = 0,
    evidence_note: str = "",
) -> SourceReference:
    """Create a concise SourceReference preserving retrieval scores separately from evidence metadata."""
    snippet_source = matched_text or memory.summary or memory.original_content
    ev_dates = [
        f"{ev.event_title}: {format_event_date_label(ev.event_date, ev.date_precision)}"
        for ev in (timeline_events or [])
    ]
    return SourceReference(
        memory_id=memory.id,
        title=memory.title,
        created_at=memory.created_at,
        created_display=format_timestamp(memory.created_at),
        category=memory.category,
        person=memory.person,
        source_type=memory.source_type,
        score=float(semantic_score) if semantic_score is not None else None,
        snippet=truncate_text(" ".join(snippet_source.split()), max_chars=240),
        rrf_score=float(rrf_score) if rrf_score is not None else None,
        retrieval_sources=list(retrieval_sources),
        rerank_score=float(rerank_score) if rerank_score is not None else None,
        reranked=bool(reranked),
        event_dates=ev_dates,
        evidence_type=evidence_type,
        hop_depth=int(hop_depth),
        evidence_note=evidence_note,
    )


def generate_suggested_questions(
    db_path: Path | None = None,
    limit: int = 4,
) -> list[tuple[str, str, str]]:
    """Build suggested starter questions grounded strictly in actually saved memories."""
    memories = list_memories(limit=25, db_path=db_path)
    suggestions: list[tuple[str, str, str]] = []
    seen_q: set[str] = set()

    def _add(label: str, q_text: str, icon: str) -> None:
        if q_text.lower() not in seen_q and len(suggestions) < limit:
            seen_q.add(q_text.lower())
            suggestions.append((label, q_text, icon))

    for mem in memories:
        entities = mem.entities or {}
        if entities.get("courses"):
            course = entities["courses"][0]
            _add("Courses", f"Who recommended {course} and what else connects to it?", ":material/school:")
        if entities.get("projects"):
            proj = entities["projects"][0]
            _add("Projects", f"What did I build in {proj}?", ":material/build:")
        if entities.get("technologies"):
            tech = entities["technologies"][0]
            _add("Topics", f"Show me everything related to {tech}.", ":material/code:")
        if mem.person or entities.get("people"):
            person = mem.person.split(",")[0].strip() if mem.person else entities["people"][0]
            if person:
                _add("People", f"What did {person} recommend or discuss with me?", ":material/person:")
        if len(suggestions) >= limit:
            break

    if memories and len(suggestions) < limit:
        _add("History", "Show my learning history chronologically.", ":material/timeline:")
        _add("Saved Notes", f"Summarize what I saved about {memories[0].title}.", ":material/summarize:")

    defaults: tuple[tuple[str, str, str], ...] = (
        ("Learning & Courses", "Which Python course did my friend recommend?", ":material/school:"),
        ("Timeline History", "Show my learning history chronologically.", ":material/timeline:"),
        ("Projects", "Which projects did I work on?", ":material/build:"),
        ("People & Notes", "What did I discuss with my mentor or friends?", ":material/forum:"),
    )
    for item in defaults:
        if len(suggestions) >= limit:
            break
        _add(*item)

    return suggestions[:limit]


def generate_followup_suggestions(
    question: str,
    sources: list[SourceReference],
    memories_by_id: dict[int, Memory] | None = None,
    db_path: Path | None = None,
    limit: int = 3,
) -> list[str]:
    """Suggest grounded follow-up questions based on cited source memories and entities."""
    if not sources:
        return []
    suggestions: list[str] = []
    seen: set[str] = {question.strip().lower()}

    def _add(prompt_q: str) -> None:
        norm = prompt_q.strip().lower()
        if norm not in seen and len(suggestions) < limit:
            seen.add(norm)
            suggestions.append(prompt_q.strip())

    mem_lookup = memories_by_id or {}
    for src in sources[:3]:
        mem = mem_lookup.get(src.memory_id)
        if mem is not None:
            techs = (mem.entities or {}).get("technologies", [])
            projects = (mem.entities or {}).get("projects", [])
            courses = (mem.entities or {}).get("courses", [])
            if courses:
                _add(f"What did I learn after {courses[0]}?")
            if techs:
                _add(f"Which projects did I build using {techs[0]}?")
            if projects:
                _add(f"Show timeline events for {projects[0]}.")
        if src.person:
            first_p = src.person.split(",")[0].strip()
            if first_p:
                _add(f"What else did {first_p} mention?")
        if src.event_dates:
            _add("Show these events chronologically.")

    if len(suggestions) < limit:
        _add(f"Are there any other memories connected to {sources[0].title}?")
    return suggestions[:limit]


def _collect_related_previews(
    source_ids: list[int],
    *,
    db_path: Path | None = None,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Gather unique related memories connected to the cited RAG sources."""
    seen_ids = set(source_ids)
    previews: list[dict[str, Any]] = []
    for mid in source_ids:
        for rel in get_related_memories(mid, db_path=db_path):
            other: Memory = rel["related_memory"]
            if other.id in seen_ids:
                continue
            seen_ids.add(other.id)
            previews.append(
                {
                    "memory_id": other.id,
                    "title": other.title,
                    "category": other.category,
                    "relationship_type": rel["relationship_type"],
                    "explanation": rel["explanation"],
                    "confidence": rel["confidence"],
                }
            )
            if len(previews) >= limit:
                return previews
    return previews


def ask_recallme(
    question: str,
    top_k: int | None = None,
    min_score: float = 0.25,
    semantic_top_k: int | None = None,
    keyword_top_k: int | None = None,
    rrf_k: int | None = None,
    rerank: bool | None = None,
    candidate_top_k: int | None = None,
    rerank_threshold: float | None = None,
    reranker_model: Any | None = None,
    conversation_id: int | None = None,
    use_conversation_context: bool | None = None,
    rewrite_question: bool | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
    save_history: bool = True,
    enable_multihop: bool | None = None,
    max_hops: int | None = None,
) -> RAGResponse:
    """Run contextual rewrite + smart multi-query/hybrid/timeline/multi-hop retrieval + grounded Gemini."""
    cleaned_question = clean_whitespace(question)
    if not cleaned_question:
        return RAGResponse(
            question="",
            answer="",
            found=False,
            error="Please enter a question about your saved memories.",
            conversation_id=conversation_id,
        )

    context_enabled = (
        config.CONVERSATION_CONTEXT_ENABLED
        if use_conversation_context is None
        else bool(use_conversation_context)
    )
    rewrite_enabled = (
        config.CONVERSATION_REWRITE_ENABLED
        if rewrite_question is None
        else bool(rewrite_question)
    )

    retrieval_query = cleaned_question
    was_rewritten = False

    if context_enabled and conversation_id is not None:
        conv_history = list_chat_history(
            limit=config.CONVERSATION_CONTEXT_TURNS,
            conversation_id=conversation_id,
            db_path=db_path,
        )
        conv_context = build_conversation_context(conv_history)
        if rewrite_enabled and conv_context and needs_question_rewrite(cleaned_question, has_history=True):
            try:
                rewritten = rewrite_followup_question(
                    question=cleaned_question,
                    conversation_context=conv_context,
                    api_key=api_key,
                    model=model,
                    client=llm_client,
                )
                if rewritten and rewritten != cleaned_question:
                    retrieval_query = rewritten
                    was_rewritten = True
            except (LLMConfigurationError, LLMServiceError) as exc:
                return RAGResponse(
                    question=cleaned_question,
                    answer="",
                    found=False,
                    error=str(exc),
                    conversation_id=conversation_id,
                )

    resolved_top_k = max(
        1, int(top_k if top_k is not None else config.RERANKER_FINAL_TOP_K)
    )
    try:
        retrieval = smart_retrieve(
            query=retrieval_query,
            top_k=resolved_top_k,
            min_semantic_score=min_score,
            semantic_top_k=semantic_top_k,
            keyword_top_k=keyword_top_k,
            rrf_k=rrf_k,
            rerank=rerank,
            candidate_top_k=candidate_top_k,
            rerank_threshold=rerank_threshold,
            reranker_model=reranker_model,
            db_path=db_path,
            chroma_dir=chroma_dir,
            enable_multihop=enable_multihop,
            max_hops=max_hops,
        )
    except Exception as exc:
        return RAGResponse(
            question=cleaned_question,
            answer="",
            found=False,
            error=f"Failed to search saved memories: {exc}",
            conversation_id=conversation_id,
            rewritten_question=retrieval_query if was_rewritten else None,
            was_rewritten=was_rewritten,
        )

    combined_results = retrieval["candidates"]
    events_by_mem_id: dict[int, list[TimelineEvent]] = retrieval["events_by_memory_id"]
    evidence_assessment: EvidenceAssessment = retrieval["evidence"]
    multihop_res = retrieval["multihop"]

    if not combined_results:
        chat_id: int | None = None
        final_conv_id = conversation_id
        if save_history:
            saved = save_chat_message(
                cleaned_question,
                NO_MEMORY_RESPONSE,
                conversation_id=conversation_id,
                db_path=db_path,
            )
            chat_id = saved.id
            final_conv_id = saved.conversation_id
        return RAGResponse(
            question=cleaned_question,
            answer=NO_MEMORY_RESPONSE,
            sources=[],
            found=False,
            chat_id=chat_id,
            conversation_id=final_conv_id,
            rewritten_question=retrieval_query if was_rewritten else None,
            was_rewritten=was_rewritten,
            evidence=evidence_assessment,
        )

    context_blocks: list[str] = []
    sources: list[SourceReference] = []
    memories_by_id: dict[int, Memory] = {}
    for item in combined_results:
        memory: Memory = item["memory"]
        memories_by_id[memory.id] = memory
        semantic_score = item.get("semantic_score")
        rrf_score = item.get("rrf_score")
        retrieval_sources = list(item.get("retrieval_sources") or [])
        rerank_score = item.get("rerank_score")
        reranked = bool(item.get("reranked", False))
        matched_text: str = str(item.get("matched_text", ""))
        mem_events = events_by_mem_id.get(memory.id, [])
        context_blocks.append(
            _format_memory_context(memory, matched_text, timeline_events=mem_events)
        )
        sources.append(
            _build_source_reference(
                memory=memory,
                semantic_score=semantic_score,
                rrf_score=rrf_score,
                retrieval_sources=retrieval_sources,
                matched_text=matched_text,
                rerank_score=rerank_score,
                reranked=reranked,
                timeline_events=mem_events,
                evidence_type=str(item.get("_evidence_kind") or "direct"),
                hop_depth=int(item.get("_hop_depth") or 0),
                evidence_note=str(item.get("_hop_explanation") or ""),
            )
        )

    try:
        answer = generate_grounded_answer(
            question=cleaned_question,
            context_blocks=context_blocks,
            api_key=api_key,
            model=model,
            client=llm_client,
            clarified_question=retrieval_query if was_rewritten else None,
            evidence_guidance=evidence_assessment.guidance_text,
        )
    except (LLMConfigurationError, LLMServiceError) as exc:
        return RAGResponse(
            question=cleaned_question,
            answer="",
            sources=sources,
            found=False,
            error=str(exc),
            conversation_id=conversation_id,
            rewritten_question=retrieval_query if was_rewritten else None,
            was_rewritten=was_rewritten,
            evidence=evidence_assessment,
        )

    normalized_answer = answer.strip()
    is_not_found = normalized_answer == NO_MEMORY_RESPONSE or (
        NO_MEMORY_RESPONSE.lower() in normalized_answer.lower()
        and len(normalized_answer) <= len(NO_MEMORY_RESPONSE) + 12
    )

    if is_not_found:
        final_answer = NO_MEMORY_RESPONSE
        final_sources = []
        final_evidence = EvidenceAssessment(evidence_level="None")
        followups: list[str] = []
        rel_previews: list[dict[str, Any]] = []
    else:
        final_answer = enforce_incomplete_disclosure(
            normalized_answer,
            evidence_assessment,
            no_memory_response=NO_MEMORY_RESPONSE,
        )
        final_sources = sources
        final_evidence = evidence_assessment
        followups = generate_followup_suggestions(
            cleaned_question,
            final_sources,
            memories_by_id=memories_by_id,
            db_path=db_path,
        )
        rel_previews = _collect_related_previews(
            [s.memory_id for s in final_sources],
            db_path=db_path,
        )

    chat_id = None
    final_conv_id = conversation_id
    if save_history:
        saved = save_chat_message(
            cleaned_question,
            final_answer,
            conversation_id=conversation_id,
            db_path=db_path,
        )
        chat_id = saved.id
        final_conv_id = saved.conversation_id

    return RAGResponse(
        question=cleaned_question,
        answer=final_answer,
        sources=final_sources,
        found=not is_not_found,
        chat_id=chat_id,
        conversation_id=final_conv_id,
        rewritten_question=retrieval_query if was_rewritten else None,
        was_rewritten=was_rewritten,
        evidence=final_evidence,
        reasoning_chains=list(multihop_res.reasoning_chains) if not is_not_found else [],
        followup_suggestions=followups,
        related_previews=rel_previews,
    )
