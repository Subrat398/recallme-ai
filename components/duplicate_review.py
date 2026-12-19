"""Dark-mode Duplicate Review UI component (Save Anyway, Discard, or Merge)."""

from __future__ import annotations

import html
from typing import Any, Callable

import streamlit as st

from components.theme import COLORS, svg_icon
from database.models import Memory
from services.audio_service import save_audio_memory
from services.document_service import save_pdf_memory
from services.duplicate_service import (
    check_duplicate_memory,
    cleanup_staged_upload,
    merge_memories,
)
from services.memory_service import create_memory
from services.ocr_service import save_image_memory
from utils.helpers import clean_whitespace, format_timestamp, parse_tags, truncate_text


def commit_pending_memory(pending: dict[str, Any]) -> Memory:
    """Persist a reviewed pending memory candidate as a separate new memory."""
    source_type = str(pending.get("source_type", "text"))
    title = str(pending.get("title", ""))
    content = str(pending.get("content", ""))
    extracted_text = pending.get("extracted_text")
    category = str(pending.get("category", "Important Information"))
    person = str(pending.get("person", ""))
    tags = pending.get("tags")
    summary = pending.get("summary")

    if source_type == "audio":
        return save_audio_memory(
            filename=str(pending.get("filename", "audio.wav")),
            file_bytes=bytes(pending.get("file_bytes", b"")),
            title=title,
            transcript=str(extracted_text or content),
            category=category,
            person=person,
            tags=tags,
            summary=summary,
        )
    if source_type == "image":
        return save_image_memory(
            filename=str(pending.get("filename", "image.png")),
            file_bytes=bytes(pending.get("file_bytes", b"")),
            title=title,
            extracted_text=str(extracted_text or content),
            category=category,
            person=person,
            tags=tags,
            summary=summary,
        )
    if source_type == "pdf":
        return save_pdf_memory(
            filename=str(pending.get("filename", "document.pdf")),
            file_bytes=bytes(pending.get("file_bytes", b"")),
            title=title,
            extracted_text=str(extracted_text or content),
            page_count=int(pending.get("page_count", 1)),
            category=category,
            person=person,
            tags=tags,
            summary=summary,
        )

    return create_memory(
        title=title,
        original_content=content,
        category=category,
        person=person,
        tags=tags,
        source_type="text",
        summary=summary,
    )


def discard_pending_memory(pending: dict[str, Any] | None) -> None:
    """Discard a pending duplicate candidate and clean up any temporary staged file."""
    if pending:
        cleanup_staged_upload(pending.get("staged_path"))


def queue_or_save_memory(
    pending_payload: dict[str, Any],
    *,
    origin: str = "add_memory",
) -> Memory | None:
    """Run existing duplicate check before saving; queue review UI if a match is found."""
    cleaned_title = clean_whitespace(str(pending_payload.get("title", "")))
    cleaned_body = clean_whitespace(
        str(pending_payload.get("extracted_text") or pending_payload.get("content") or "")
    )
    if not cleaned_title:
        raise ValueError("Title cannot be empty.")
    if not cleaned_body:
        raise ValueError("Memory content cannot be empty.")

    dup_result = check_duplicate_memory(
        title=cleaned_title,
        content=str(pending_payload.get("content", "")),
        extracted_text=pending_payload.get("extracted_text"),  # type: ignore[arg-type]
        category=str(pending_payload.get("category", "")),
        person=str(pending_payload.get("person", "")),
    )
    if dup_result.get("has_duplicates"):
        payload = dict(pending_payload)
        payload["check_result"] = dup_result
        payload["origin"] = origin
        st.session_state.pending_duplicate_review = payload
        st.rerun()
        return None

    saved = commit_pending_memory(pending_payload)
    cleanup_staged_upload(pending_payload.get("staged_path"))
    return saved


def _finalize_duplicate_resolution(
    pending: dict[str, Any],
    notice_level: str,
    notice_message: str,
    on_clear_draft_fn: Callable[[str], None] | None = None,
) -> None:
    """Reset the originating draft form without disturbing unrelated chat state."""
    st.session_state.pop("pending_duplicate_review", None)
    origin = str(pending.get("origin", "add_memory"))
    src_type = str(pending.get("source_type", "text"))

    if origin == "quick_save":
        st.session_state.reset_quick_attach_form = True
        st.session_state.quick_save_notice = (notice_level, notice_message)
    else:
        if src_type == "text":
            st.session_state.reset_add_form = True
        elif on_clear_draft_fn is not None:
            on_clear_draft_fn(src_type)
        st.session_state.duplicate_resolution_notice = (notice_level, notice_message)
    st.rerun()


def render_duplicate_review_panel(
    on_clear_draft_fn: Callable[[str], None] | None = None,
    origin_filter: str | None = None,
) -> None:
    """Render side-by-side duplicate review controls when a possible duplicate is queued."""
    pending: dict[str, Any] | None = st.session_state.get("pending_duplicate_review")
    if not pending:
        return
    if origin_filter is not None and pending.get("origin", "add_memory") != origin_filter:
        return

    check_result: dict[str, Any] = pending.get("check_result") or {}
    candidates: list[dict[str, Any]] = list(check_result.get("candidates") or [])
    if not candidates:
        st.session_state.pop("pending_duplicate_review", None)
        return

    level = str(check_result.get("level", "medium"))
    is_high = level == "high"
    alert_fn = st.warning if is_high else st.info
    headline = (
        "Possible Duplicate Detected — Likely matches an existing saved memory."
        if is_high
        else "Related Memory Found — This note overlaps with an existing memory."
    )

    with st.container(border=True):
        alert_fn(headline)

        # Allow selecting among flagged matches if multiple were detected
        if len(candidates) > 1:
            selected_idx = st.selectbox(
                "Existing memory to compare / merge with",
                options=list(range(len(candidates))),
                format_func=lambda idx: (
                    f"#{candidates[idx]['memory'].id}: {candidates[idx]['memory'].title} "
                    f"({candidates[idx]['level'].upper()})"
                ),
                key="dup_candidate_select",
            )
        else:
            selected_idx = 0

        chosen = candidates[selected_idx]
        existing_mem: Memory = chosen["memory"]

        left_col, right_col = st.columns(2, gap="medium")
        with left_col:
            with st.container(border=True):
                st.markdown("##### New Memory (Pending)")
                st.write(f"**Title:** {pending.get('title', '')}")
                st.caption(
                    f"Source: {str(pending.get('source_type', 'text')).upper()} • "
                    f"Category: {pending.get('category', 'Important Information')}"
                )
                preview_new = str(pending.get("extracted_text") or pending.get("content") or "")
                st.write(truncate_text(preview_new, max_chars=320))
                new_tags = parse_tags(pending.get("tags"))
                if new_tags:
                    st.caption("Tags: " + ", ".join(f"#{t}" for t in new_tags))

        with right_col:
            with st.container(border=True):
                st.markdown(f"##### Existing Memory #{existing_mem.id}")
                st.write(f"**Title:** {existing_mem.title}")
                st.caption(
                    f"Created: {format_timestamp(existing_mem.created_at)} • "
                    f"Category: {existing_mem.category}"
                )

                # Display honest separate scores (cosine vs Cross-Encoder logit)
                badges: list[str] = []
                level_label = "Likely Duplicate" if chosen["level"] == "high" else "Possibly Related"
                badges.append(f"<span class='rm-badge rm-badge-cat'>{html.escape(level_label)}</span>")
                if chosen.get("is_exact_match"):
                    badges.append("<span class='rm-badge rm-badge-score'>Exact match</span>")
                if chosen.get("semantic_score") is not None:
                    pct = round(max(0.0, min(1.0, float(chosen["semantic_score"]))) * 100)
                    badges.append(f"<span class='rm-badge rm-badge-score'>{pct}% semantic</span>")
                if chosen.get("rerank_score") is not None:
                    badges.append(
                        f"<span class='rm-badge rm-badge-score'>Relevance {float(chosen['rerank_score']):+.2f}</span>"
                    )
                st.markdown(
                    f"<div style='display:flex;gap:0.35rem;flex-wrap:wrap;margin-bottom:0.4rem;'>"
                    f"{''.join(badges)}</div>",
                    unsafe_allow_html=True,
                )

                existing_preview = existing_mem.extracted_text or existing_mem.original_content
                st.write(truncate_text(existing_preview, max_chars=320))
                if existing_mem.summary:
                    st.caption(f"Summary: {existing_mem.summary}")
                if existing_mem.tags:
                    st.caption("Tags: " + ", ".join(f"#{t}" for t in existing_mem.tags))

        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3, gap="small")

        with c1:
            if st.button(
                "Merge Memories",
                key="dup_merge_btn",
                icon=":material/merge_type:",
                type="primary",
                width="stretch",
            ):
                try:
                    with st.spinner("Safely merging memories and updating embeddings..."):
                        merge_res = merge_memories(
                            target_memory_id=existing_mem.id,
                            new_title=str(pending.get("title", "")),
                            new_content=str(pending.get("content", "")),
                            new_extracted_text=pending.get("extracted_text"),
                            new_person=str(pending.get("person", "")),
                            new_tags=pending.get("tags"),
                            new_source_type=str(pending.get("source_type", "text")),
                            staged_upload_path=pending.get("staged_path"),
                        )
                    merged_mem: Memory = merge_res["memory"]
                    _finalize_duplicate_resolution(
                        pending,
                        "success",
                        f"Merged new information into Memory #{merged_mem.id}: {merged_mem.title}.",
                        on_clear_draft_fn=on_clear_draft_fn,
                    )
                except Exception as exc:
                    st.error(f"Could not merge memories: {exc}")

        with c2:
            if st.button(
                "Save Anyway",
                key="dup_save_anyway_btn",
                icon=":material/add_circle:",
                width="stretch",
            ):
                try:
                    with st.spinner("Saving as a separate memory..."):
                        saved_mem = commit_pending_memory(pending)
                    cleanup_staged_upload(pending.get("staged_path"))
                    _finalize_duplicate_resolution(
                        pending,
                        "success",
                        f"Saved separate memory #{saved_mem.id}: {saved_mem.title}.",
                        on_clear_draft_fn=on_clear_draft_fn,
                    )
                except Exception as exc:
                    st.error(f"Could not save memory: {exc}")

        with c3:
            if st.button(
                "Discard New Memory",
                key="dup_discard_btn",
                icon=":material/delete_sweep:",
                width="stretch",
            ):
                discard_pending_memory(pending)
                _finalize_duplicate_resolution(
                    pending,
                    "info",
                    "Discarded new memory without saving.",
                    on_clear_draft_fn=on_clear_draft_fn,
                )
