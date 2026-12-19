"""Dedicated dark-mode Related Memories graph exploration page (Phase 7 Update 3)."""

from __future__ import annotations

import html
import streamlit as st

from components.memory_cards import show_memory_details_dialog
from components.theme import COLORS, render_empty_state, render_page_header, svg_icon
from database.models import Memory, MemoryRelationship
from services.connection_service import (
    delete_relationship,
    discover_all_missing_relationships,
    list_all_relationships,
)
from services.memory_service import list_memories
from utils.config import RELATIONSHIP_TYPES
from utils.helpers import format_timestamp, truncate_text


def render_related_memories_page() -> None:
    """Render the dedicated Related Memories explorer page."""
    render_page_header(
        "CONNECTIONS",
        "Related Memories",
        "Explore factual connections discovered across your saved notes, courses, people, and projects.",
    )

    all_memories = list_memories()
    all_rels = list_all_relationships()

    connected_ids: set[int] = set()
    rel_types_present: set[str] = set()
    for row in all_rels:
        rel: MemoryRelationship = row["relationship"]
        connected_ids.add(rel.source_memory_id)
        connected_ids.add(rel.target_memory_id)
        rel_types_present.add(rel.relationship_type)

    k1, k2, k3 = st.columns(3, gap="medium")
    k1.metric("Total Connections", len(all_rels))
    k2.metric("Connected Memories", len(connected_ids))
    k3.metric("Active Relationship Types", len(rel_types_present))

    with st.container(border=True):
        c_mem, c_type, c_btn = st.columns([2.2, 1.5, 1.3], vertical_alignment="bottom")
        mem_options: list[int | None] = [None] + [m.id for m in all_memories]
        mem_labels = {None: "All Memories"} | {
            m.id: f"#{m.id}: {truncate_text(m.title, 36)}" for m in all_memories
        }
        with c_mem:
            selected_mem_id = st.selectbox(
                "Filter by Memory",
                options=mem_options,
                format_func=lambda mid: mem_labels.get(mid, str(mid)),
                key="rel_page_mem_filter",
            )
        with c_type:
            selected_rel_type = st.selectbox(
                "Relationship Type",
                options=("All",) + RELATIONSHIP_TYPES,
                key="rel_page_type_filter",
            )
        with c_btn:
            if st.button(
                "Discover Connections",
                key="rel_discover_now_btn",
                icon=":material/hub:",
                type="primary",
                width="stretch",
                disabled=len(all_memories) < 2,
            ):
                with st.spinner("Analyzing shared entities, tags, and summaries..."):
                    res = discover_all_missing_relationships()
                st.success(
                    f"Scanned {res['memories_scanned']} memories; "
                    f"saved {res['connections_created']} new connection(s)."
                )
                st.rerun()

    filtered = list_all_relationships(
        memory_id=selected_mem_id,
        relationship_type=selected_rel_type,
    )

    if not filtered:
        with st.container(border=True):
            render_empty_state(
                "layers",
                "No related memories found yet",
                (
                    "Save at least two memories sharing people, technologies, courses, projects, "
                    "or topics — or click Discover Connections above."
                ),
            )
        return

    st.caption(f"Showing {len(filtered)} connection(s)")
    link_svg = svg_icon("text", size=14, color=COLORS["accent"])

    for item in filtered:
        rel: MemoryRelationship = item["relationship"]
        src: Memory = item["source_memory"]
        tgt: Memory = item["target_memory"]
        conf_pct = round(rel.confidence * 100)

        with st.container(border=True):
            top_l, top_r = st.columns([3.5, 1.5], vertical_alignment="center")
            with top_l:
                st.markdown(
                    f"<div class='rm-card-title'>{link_svg} "
                    f"{html.escape(src.title)} "
                    f"<span style='color:{COLORS['accent']};'>→ {html.escape(rel.relationship_type)} →</span> "
                    f"{html.escape(tgt.title)}</div>"
                    f"<div class='rm-card-meta'>#{src.id} → #{tgt.id} • {html.escape(format_timestamp(rel.updated_at))}</div>",
                    unsafe_allow_html=True,
                )
            with top_r:
                st.markdown(
                    f"<div class='rm-card-badges'>"
                    f"<span class='rm-badge rm-badge-cat'>{html.escape(rel.relationship_type)}</span>"
                    f"<span class='rm-badge rm-badge-score'>{conf_pct}% confidence</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"<div class='rm-card-summary'>{html.escape(rel.explanation)}</div>",
                unsafe_allow_html=True,
            )

            with st.container(horizontal=True, gap="small"):
                if st.button(
                    f"Open #{src.id}",
                    key=f"rel_open_src_{rel.id}",
                    icon=":material/visibility:",
                    width="content",
                ):
                    show_memory_details_dialog(src)
                if st.button(
                    f"Open #{tgt.id}",
                    key=f"rel_open_tgt_{rel.id}",
                    icon=":material/visibility:",
                    width="content",
                ):
                    show_memory_details_dialog(tgt)
                if st.button(
                    "Remove",
                    key=f"rel_del_btn_{rel.id}",
                    icon=":material/link_off:",
                    width="content",
                ):
                    delete_relationship(rel.id)
                    st.toast("Removed memory connection.")
                    st.rerun()
