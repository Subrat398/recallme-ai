"""Chronological Memory Timeline & Personal History explorer page (Phase 7 Update 4)."""

from __future__ import annotations

from calendar import month_name
import html
import streamlit as st

from components.memory_cards import show_memory_details_dialog
from components.theme import COLORS, render_empty_state, render_page_header, svg_icon
from database.models import Memory, TimelineEvent
from services.memory_service import list_memories
from services.timeline_service import (
    backfill_timeline_events,
    create_timeline_event,
    delete_timeline_event,
    get_timeline_filter_options,
    get_timeline_stats,
    list_timeline_events,
    update_timeline_event,
)
from utils.config import TIMELINE_CATEGORIES, TIMELINE_DATE_PRECISIONS
from utils.helpers import truncate_text


def _month_label(month_code: str) -> str:
    """Format '03' as '03 - March' cleanly for dropdowns."""
    if month_code == "All":
        return "All Months"
    try:
        m_num = int(month_code)
        if 1 <= m_num <= 12:
            return f"{m_num:02d} — {month_name[m_num]}"
    except ValueError:
        pass
    return month_code


def render_memory_timeline_page() -> None:
    """Render the chronological Memory Timeline page with filters and manual event CRUD."""
    render_page_header(
        "TIMELINE",
        "Memory Timeline",
        (
            "Chronological history of your learning, projects, courses, recommendations, "
            "and milestones — keeping event dates clearly separate from when each memory was saved."
        ),
    )

    all_memories = list_memories()
    stats = get_timeline_stats()
    options = get_timeline_filter_options()

    k1, k2, k3 = st.columns(3, gap="medium")
    k1.metric("Total Timeline Events", int(stats["total_events"]))
    k2.metric("Dated Events", int(stats["dated_events"]))
    k3.metric("Unknown Event Dates", int(stats["unknown_date_events"]))

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4, gap="small")
        with f1:
            selected_year = st.selectbox(
                "Year",
                options=["All"] + options["years"],
                key="tl_filter_year",
            )
        with f2:
            selected_month = st.selectbox(
                "Month",
                options=["All"] + options["months"],
                format_func=_month_label,
                key="tl_filter_month",
            )
        with f3:
            cat_opts = ["All"] + list(
                dict.fromkeys(list(TIMELINE_CATEGORIES) + options["categories"])
            )
            selected_category = st.selectbox(
                "Category",
                options=cat_opts,
                key="tl_filter_category",
            )
        with f4:
            selected_sort_label = st.selectbox(
                "Sort Order",
                options=["Newest first", "Oldest first"],
                key="tl_sort_order",
            )
            sort_order = "oldest" if selected_sort_label == "Oldest first" else "newest"

        p1, p2, p3 = st.columns(3, gap="small")
        with p1:
            selected_person = st.selectbox(
                "People",
                options=["All"] + options["people"],
                key="tl_filter_person",
            )
        with p2:
            selected_tech = st.selectbox(
                "Technologies",
                options=["All"] + options["technologies"],
                key="tl_filter_tech",
            )
        with p3:
            selected_project = st.selectbox(
                "Projects",
                options=["All"] + options["projects"],
                key="tl_filter_project",
            )

        with st.container(horizontal=True, gap="small"):
            if st.button(
                "Extract Missing Timeline Events",
                key="tl_backfill_btn",
                icon=":material/auto_awesome:",
                type="primary",
                width="content",
                disabled=len(all_memories) == 0,
            ):
                with st.spinner("Extracting timeline events from memories..."):
                    res = backfill_timeline_events()
                st.success(
                    f"Scanned {res['memories_scanned']} memories; "
                    f"added {res['events_created']} event(s)."
                )
                st.rerun()

    with st.expander("Add Timeline Event Manually", expanded=False):
        if not all_memories:
            st.caption("Save at least one memory first before attaching manual timeline events.")
        else:
            mem_ids = [m.id for m in all_memories]
            mem_labels = {
                m.id: f"#{m.id}: {truncate_text(m.title, 48)} (Saved {m.created_at[:10]})"
                for m in all_memories
            }
            with st.form("tl_add_manual_form", clear_on_submit=True):
                m_col, c_col = st.columns([2, 1])
                with m_col:
                    add_mem_id = st.selectbox(
                        "Linked Memory",
                        options=mem_ids,
                        format_func=lambda mid: mem_labels.get(mid, str(mid)),
                        key="tl_add_mem_id",
                    )
                with c_col:
                    add_cat = st.selectbox(
                        "Event Category",
                        options=TIMELINE_CATEGORIES,
                        key="tl_add_cat",
                    )

                add_title = st.text_input(
                    "Event Title",
                    key="tl_add_title",
                    placeholder="e.g., Started Python for Everybody course",
                )
                d_col, p_col, e_col = st.columns([1.2, 1.0, 1.8])
                with d_col:
                    add_date = st.text_input(
                        "Event Date (optional)",
                        key="tl_add_date",
                        placeholder="YYYY-MM-DD, YYYY-MM, YYYY, or blank",
                    )
                with p_col:
                    add_prec = st.selectbox(
                        "Date Precision",
                        options=("auto",) + TIMELINE_DATE_PRECISIONS,
                        key="tl_add_prec",
                    )
                with e_col:
                    add_entities = st.text_input(
                        "People / Tech / Projects (comma-separated)",
                        key="tl_add_entities",
                        placeholder="e.g., Rahul, Python, Coursera",
                    )
                add_desc = st.text_area(
                    "Event Description",
                    key="tl_add_desc",
                    height=80,
                    placeholder="Concise summary of what happened on this date...",
                )
                add_submitted = st.form_submit_button(
                    "Add Timeline Event",
                    icon=":material/add:",
                    type="primary",
                )
                if add_submitted:
                    try:
                        effective_date = "" if add_prec == "unknown" else add_date
                        effective_prec = None if add_prec == "auto" else add_prec
                        create_timeline_event(
                            memory_id=int(add_mem_id),
                            event_title=add_title,
                            event_description=add_desc,
                            event_date=effective_date,
                            date_precision=effective_prec,
                            event_category=add_cat,
                            entities=add_entities,
                            is_manual=True,
                            strict_date=True,
                        )
                        st.toast("Timeline event added.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    filtered = list_timeline_events(
        year=selected_year,
        month=selected_month,
        category=selected_category,
        person=selected_person,
        technology=selected_tech,
        project=selected_project,
        sort_order=sort_order,
    )

    if not filtered:
        with st.container(border=True):
            render_empty_state(
                "calendar",
                "No timeline events match these filters",
                (
                    "Save memories with historical notes or dates, click Extract Missing Timeline Events, "
                    "or add a timeline event manually above."
                ),
            )
        return

    st.caption(f"Showing {len(filtered)} timeline event(s)")
    cal_svg = svg_icon("calendar", size=14, color=COLORS["accent"])
    clock_svg = svg_icon("clock", size=12, color=COLORS["muted"])

    for row in filtered:
        ev: TimelineEvent = row["event"]
        mem: Memory = row["memory"]
        ev_date_label: str = str(row["event_date_display"])
        saved_label: str = str(row["saved_date_display"])
        edit_key = f"tl_editing_{ev.id}"

        with st.container(border=True):
            head_l, head_r = st.columns([3.3, 1.7], vertical_alignment="center")
            with head_l:
                st.markdown(
                    f"<div class='rm-card-title'>{cal_svg} {html.escape(ev.event_title)}</div>"
                    f"<div class='rm-card-meta'>{clock_svg} "
                    f"<strong>Event Date:</strong> {html.escape(ev_date_label)} "
                    f"&nbsp;•&nbsp; <strong>Memory Saved:</strong> {html.escape(saved_label)}</div>",
                    unsafe_allow_html=True,
                )
            with head_r:
                origin_label = "Manual" if ev.is_manual else "Auto"
                st.markdown(
                    f"<div class='rm-card-badges'>"
                    f"<span class='rm-badge rm-badge-cat'>{html.escape(ev.event_category)}</span>"
                    f"<span class='rm-badge rm-badge-src'>{origin_label}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            if ev.event_description:
                st.markdown(
                    f"<div class='rm-card-summary'>{html.escape(ev.event_description)}</div>",
                    unsafe_allow_html=True,
                )

            st.caption(f"Linked Memory: #{mem.id} — {mem.title}")

            chips: list[str] = [
                f"<span class='rm-person-chip'>{html.escape(ent)}</span>"
                for ent in ev.entities
            ]
            if not chips and mem.person:
                chips.append(
                    f"<span class='rm-person-chip'>{html.escape(mem.person)}</span>"
                )
            if chips:
                st.markdown(
                    f"<div class='rm-chip-row'>{''.join(chips)}</div>",
                    unsafe_allow_html=True,
                )

            with st.container(horizontal=True, gap="small"):
                if st.button(
                    f"Open Memory #{mem.id}",
                    key=f"tl_open_mem_{ev.id}",
                    icon=":material/visibility:",
                    width="content",
                ):
                    show_memory_details_dialog(mem)

                is_editing = bool(st.session_state.get(edit_key, False))
                if st.button(
                    "Close Edit" if is_editing else "Edit Event",
                    key=f"tl_edit_btn_{ev.id}",
                    icon=":material/close:" if is_editing else ":material/edit:",
                    width="content",
                ):
                    st.session_state[edit_key] = not is_editing
                    st.rerun()

                if st.button(
                    "Delete Event",
                    key=f"tl_del_btn_{ev.id}",
                    icon=":material/delete:",
                    width="content",
                ):
                    delete_timeline_event(ev.id)
                    st.session_state.pop(edit_key, None)
                    st.toast("Timeline event deleted.")
                    st.rerun()

            if st.session_state.get(edit_key, False):
                with st.form(key=f"tl_edit_form_{ev.id}"):
                    ed_title = st.text_input("Event Title", value=ev.event_title)
                    ed_c1, ed_c2, ed_c3 = st.columns(3)
                    with ed_c1:
                        ed_date = st.text_input(
                            "Event Date",
                            value=ev.event_date,
                            placeholder="YYYY-MM-DD, YYYY-MM, YYYY, or empty",
                        )
                    with ed_c2:
                        prec_idx = (
                            TIMELINE_DATE_PRECISIONS.index(ev.date_precision)
                            if ev.date_precision in TIMELINE_DATE_PRECISIONS
                            else 3
                        )
                        ed_prec = st.selectbox(
                            "Date Precision",
                            options=TIMELINE_DATE_PRECISIONS,
                            index=prec_idx,
                        )
                    with ed_c3:
                        cat_idx = (
                            TIMELINE_CATEGORIES.index(ev.event_category)
                            if ev.event_category in TIMELINE_CATEGORIES
                            else len(TIMELINE_CATEGORIES) - 1
                        )
                        ed_cat = st.selectbox(
                            "Category",
                            options=TIMELINE_CATEGORIES,
                            index=cat_idx,
                        )
                    ed_entities = st.text_input(
                        "Entities (comma-separated)",
                        value=", ".join(ev.entities),
                    )
                    ed_desc = st.text_area("Description", value=ev.event_description, height=70)
                    save_col, cancel_col = st.columns(2)
                    with save_col:
                        save_clicked = st.form_submit_button(
                            "Save Event Changes",
                            type="primary",
                            width="stretch",
                        )
                    with cancel_col:
                        cancel_clicked = st.form_submit_button("Cancel", width="stretch")

                    if cancel_clicked:
                        st.session_state[edit_key] = False
                        st.rerun()
                    if save_clicked:
                        try:
                            eff_date = "" if ed_prec == "unknown" else ed_date
                            update_timeline_event(
                                event_id=ev.id,
                                event_title=ed_title,
                                event_description=ed_desc,
                                event_date=eff_date,
                                date_precision=ed_prec,
                                event_category=ed_cat,
                                entities=ed_entities,
                                strict_date=True,
                            )
                            st.session_state[edit_key] = False
                            st.toast("Timeline event updated.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
