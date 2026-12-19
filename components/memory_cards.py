"""Compact dark memory card component with details dialog, inline edit, and delete confirmation."""

from __future__ import annotations

import html
import streamlit as st

from components.theme import COLORS, format_retrieval_badges, svg_icon
from database.models import Memory
from services.connection_service import get_related_memories
from services.duplicate_service import get_merge_history
from services.memory_service import delete_memory, update_memory
from services.smart_memory_service import ENTITY_LABELS, ENTITY_TYPES
from services.timeline_service import (
    format_event_date_label,
    get_timeline_events_for_memory,
)
from utils.config import DEFAULT_CATEGORIES
from utils.helpers import format_timestamp


_SOURCE_META: dict[str, tuple[str, str]] = {
    "text": ("Text", "text"),
    "audio": ("Audio", "audio"),
    "image": ("Image", "image"),
    "pdf": ("PDF", "pdf"),
}


@st.dialog("Memory Details", width="large")
def show_memory_details_dialog(memory: Memory) -> None:
    """Display full memory record metadata and extracted text in a clean modal dialog."""
    st.markdown(f"### {memory.title}")
    st.caption(
        f"Memory #{memory.id} • {memory.category} • {memory.source_type.upper()} • "
        f"Created {format_timestamp(memory.created_at)}"
    )
    if memory.person:
        st.markdown(f"**Associated People:** {memory.person}")
    if memory.tags:
        st.markdown(f"**Tags:** {', '.join(f'`#{t}`' for t in memory.tags)}")
    if memory.summary:
        st.markdown("**AI Summary**")
        st.info(memory.summary)

    if memory.entities:
        st.markdown("**Extracted Entities**")
        entity_lines: list[str] = []
        for etype in ENTITY_TYPES:
            vals = memory.entities.get(etype, [])
            if vals:
                label = ENTITY_LABELS.get(etype, etype.title())
                chips = ", ".join(f"`{v}`" for v in vals)
                entity_lines.append(f"- **{label}:** {chips}")
        if entity_lines:
            st.markdown("\n".join(entity_lines))

    if memory.source_type != "text" and memory.extracted_text:
        st.markdown("**Extracted Text / Transcript**")
        st.text_area(
            "Extracted content",
            value=memory.extracted_text,
            height=200,
            disabled=True,
            label_visibility="collapsed",
        )

    st.markdown("**Original Memory Content**")
    st.text(memory.original_content)

    merges = get_merge_history(memory.id)
    if merges:
        with st.expander(f"Merge History ({len(merges)})", expanded=False):
            for rec in merges:
                st.caption(f"{format_timestamp(rec.merged_at)} • Merged from '{rec.merged_title}' ({rec.added_source_type})")
                st.markdown(f"- {rec.added_content}")

    timeline_events = get_timeline_events_for_memory(memory.id)
    if timeline_events:
        st.markdown("**Timeline Events**")
        for ev in timeline_events:
            ev_date_str = format_event_date_label(ev.event_date, ev.date_precision)
            ent_str = f" • Entities: {', '.join(ev.entities)}" if ev.entities else ""
            st.markdown(
                f"- **{html.escape(ev.event_title)}** (`{html.escape(ev.event_category)}`) — "
                f"Event Date: `{html.escape(ev_date_str)}`{html.escape(ent_str)}"
            )
            if ev.event_description:
                st.caption(ev.event_description)

    related = get_related_memories(memory.id)
    if related:
        st.markdown("**Related Memories**")
        for item in related:
            rel_mem: Memory = item["related_memory"]
            rel_obj = item["relationship"]
            conf_pct = round(float(item["confidence"]) * 100)
            with st.container(border=True):
                r_col1, r_col2 = st.columns([3.5, 1.1], vertical_alignment="center")
                with r_col1:
                    st.markdown(
                        f"**{html.escape(rel_mem.title)}** "
                        f"(`{html.escape(item['relationship_type'])}` • {conf_pct}% confidence)"
                    )
                    st.caption(item["explanation"])
                with r_col2:
                    if st.button(
                        "Open",
                        key=f"open_rel_dlg_{memory.id}_{rel_obj.id}",
                        icon=":material/open_in_new:",
                        width="stretch",
                    ):
                        st.session_state.open_memory_dialog_id = rel_mem.id
                        st.rerun()

    if memory.updated_at != memory.created_at:
        st.caption(f"Last updated: {format_timestamp(memory.updated_at)}")


_show_memory_details_dialog = show_memory_details_dialog


def render_memory_card(
    memory: Memory,
    key_prefix: str = "card",
    similarity_score: float | None = None,
    matched_snippet: str | None = None,
    retrieval_sources: list[str] | None = None,
    rrf_score: float | None = None,
    rerank_score: float | None = None,
    reranked: bool = False,
) -> None:
    """Render a compact dark memory card with modal details, inline edit, and delete."""
    edit_state_key = f"{key_prefix}_editing_{memory.id}"
    delete_confirm_key = f"{key_prefix}_confirm_delete_{memory.id}"

    safe_title = html.escape(memory.title)
    safe_category = html.escape(memory.category)
    src_label, src_icon_name = _SOURCE_META.get(
        memory.source_type, (memory.source_type.title(), "text")
    )
    src_svg = svg_icon(src_icon_name, size=12, color=COLORS["text"])
    clock_svg = svg_icon("clock", size=12, color=COLORS["muted"])
    user_svg = svg_icon("user", size=12, color=COLORS["accent"])
    safe_summary = html.escape(memory.summary or memory.original_content)
    created_display = html.escape(format_timestamp(memory.created_at))

    score_badge = format_retrieval_badges(
        retrieval_sources=retrieval_sources,
        semantic_score=similarity_score,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
        reranked=reranked,
    )

    with st.container(border=True):
        header_col, meta_col = st.columns([3, 2.2])
        with header_col:
            st.markdown(
                f"<div class='rm-card-title'>{safe_title}</div>"
                f"<div class='rm-card-meta'>{clock_svg} <span>#{memory.id} • {created_display}</span></div>",
                unsafe_allow_html=True,
            )
        with meta_col:
            st.markdown(
                f"<div class='rm-card-badges'>"
                f"{score_badge}"
                f"<span class='rm-badge rm-badge-cat'>{safe_category}</span>"
                f"<span class='rm-badge rm-badge-src'>{src_svg} {html.escape(src_label)}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            f"<div class='rm-card-summary'>{safe_summary}</div>",
            unsafe_allow_html=True,
        )

        if matched_snippet:
            with st.expander("Matched excerpt"):
                st.caption(matched_snippet)

        meta_chips: list[str] = []
        if memory.person:
            meta_chips.append(
                f"<span class='rm-person-chip'>{user_svg} {html.escape(memory.person)}</span>"
            )
        shown_entities = 0
        person_lower = memory.person.lower() if memory.person else ""
        for etype in ENTITY_TYPES:
            label = ENTITY_LABELS.get(etype, etype.title())
            for eval_str in (memory.entities or {}).get(etype, []):
                if eval_str.lower() == person_lower:
                    continue
                if shown_entities >= 5:
                    break
                meta_chips.append(
                    f"<span class='rm-person-chip' title='{html.escape(label)}'>"
                    f"{html.escape(eval_str)}</span>"
                )
                shown_entities += 1
        for tag in memory.tags:
            meta_chips.append(f"<span class='rm-tag'>#{html.escape(tag)}</span>")

        if meta_chips:
            st.markdown(
                f"<div class='rm-chip-row'>{''.join(meta_chips)}</div>",
                unsafe_allow_html=True,
            )

        with st.container(horizontal=True, gap="small"):
            if st.button(
                "Details",
                key=f"{key_prefix}_det_btn_{memory.id}",
                icon=":material/visibility:",
                width="content",
            ):
                _show_memory_details_dialog(memory)

            is_editing = st.session_state.get(edit_state_key, False)
            if st.button(
                "Close" if is_editing else "Edit",
                key=f"{key_prefix}_edit_btn_{memory.id}",
                icon=":material/close:" if is_editing else ":material/edit:",
                width="content",
            ):
                st.session_state[edit_state_key] = not is_editing
                st.session_state[delete_confirm_key] = False
                st.rerun()

            if st.button(
                "Delete",
                key=f"{key_prefix}_del_btn_{memory.id}",
                icon=":material/delete:",
                width="content",
            ):
                st.session_state[delete_confirm_key] = True
                st.session_state[edit_state_key] = False
                st.rerun()

        if st.session_state.get(delete_confirm_key, False):
            st.warning(f"Permanently delete **{memory.title}**? This removes it from SQLite and ChromaDB.")
            c1, c2, _ = st.columns([1.3, 1.0, 3.2])
            with c1:
                if st.button(
                    "Confirm Delete",
                    key=f"{key_prefix}_confirm_del_{memory.id}",
                    icon=":material/delete_forever:",
                    type="primary",
                    width="stretch",
                ):
                    delete_memory(memory.id)
                    st.session_state.pop(delete_confirm_key, None)
                    st.toast(f"Deleted memory #{memory.id}")
                    st.rerun()
            with c2:
                if st.button(
                    "Cancel",
                    key=f"{key_prefix}_cancel_del_{memory.id}",
                    width="stretch",
                ):
                    st.session_state[delete_confirm_key] = False
                    st.rerun()

        if st.session_state.get(edit_state_key, False):
            with st.form(key=f"{key_prefix}_edit_form_{memory.id}"):
                st.markdown("##### Edit Memory")
                new_title = st.text_input(
                    "Title",
                    value=memory.title,
                    key=f"{key_prefix}_edit_title_{memory.id}",
                )
                if memory.source_type == "text":
                    new_content = st.text_area(
                        "Original Content",
                        value=memory.original_content,
                        height=130,
                        key=f"{key_prefix}_edit_content_{memory.id}",
                    )
                    new_extracted: str | None = None
                else:
                    new_content = memory.original_content
                    new_extracted = st.text_area(
                        "Extracted Text / Transcript",
                        value=memory.extracted_text,
                        height=130,
                        key=f"{key_prefix}_edit_extracted_{memory.id}",
                    )

                cat_index = (
                    DEFAULT_CATEGORIES.index(memory.category)
                    if memory.category in DEFAULT_CATEGORIES
                    else DEFAULT_CATEGORIES.index("Important Information")
                )
                row1_c1, row1_c2 = st.columns(2)
                with row1_c1:
                    new_category = st.selectbox(
                        "Category",
                        options=DEFAULT_CATEGORIES,
                        index=cat_index,
                        key=f"{key_prefix}_edit_cat_{memory.id}",
                    )
                with row1_c2:
                    new_person = st.text_input(
                        "Person / People",
                        value=memory.person,
                        placeholder="e.g., Rahul, Dr. Sharma",
                        key=f"{key_prefix}_edit_person_{memory.id}",
                    )

                new_tags = st.text_input(
                    "Tags (comma-separated)",
                    value=", ".join(memory.tags),
                    placeholder="e.g., python, course, learning",
                    key=f"{key_prefix}_edit_tags_{memory.id}",
                )
                new_summary = st.text_input(
                    "Summary (leave blank to auto-generate)",
                    value=memory.summary,
                    key=f"{key_prefix}_edit_summary_{memory.id}",
                )

                save_col, cancel_col = st.columns(2)
                submitted = save_col.form_submit_button(
                    "Save Changes", type="primary", width="stretch"
                )
                cancelled = cancel_col.form_submit_button(
                    "Cancel", width="stretch"
                )

                if cancelled:
                    st.session_state[edit_state_key] = False
                    st.rerun()

                if submitted:
                    try:
                        update_memory(
                            memory_id=memory.id,
                            title=new_title,
                            original_content=new_content,
                            category=new_category,
                            person=new_person,
                            tags=new_tags,
                            summary=new_summary,
                            extracted_text=new_extracted,
                        )
                        st.session_state[edit_state_key] = False
                        st.toast("Memory updated!")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
