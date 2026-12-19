"""Personal memory dashboard component with real SQLite metrics, charts, and quick actions."""

from __future__ import annotations

from datetime import datetime
import html
import pandas as pd
import streamlit as st

from components.memory_cards import render_memory_card
from components.theme import COLORS, render_empty_state, render_page_header, svg_icon
from services.insights_service import get_personal_insights
from services.memory_service import get_memory_activity, list_memories
from utils.helpers import format_timestamp


def _go_to_page(page_name: str) -> None:
    """Callback to switch active sidebar navigation page safely."""
    st.session_state.current_page = page_name


def _time_greeting() -> str:
    """Return an appropriate greeting based on local time."""
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    if hour < 17:
        return "Good afternoon"
    return "Good evening"


def _kpi_card_html(icon_name: str, label: str, value: int, accent: str = COLORS["accent"]) -> str:
    """Render a compact dark KPI metric card using inline SVG icons."""
    icon_svg = svg_icon(icon_name, size=16, color=accent)
    safe_label = html.escape(label)
    return (
        f"<div class='rm-kpi-card' style='border-top: 2px solid {accent};'>"
        f"<div class='rm-kpi-top'>"
        f"<span class='rm-kpi-label'>{safe_label}</span>"
        f"<span class='rm-kpi-icon'>{icon_svg}</span>"
        f"</div>"
        f"<div class='rm-kpi-value'>{int(value)}</div>"
        f"</div>"
    )


def render_dashboard(stats: dict[str, object]) -> None:
    """Render the RecallMe AI personal memory dashboard."""
    by_source: dict[str, int] = stats["by_source"]  # type: ignore[assignment]
    by_category: dict[str, int] = stats["by_category"]  # type: ignore[assignment]
    total_memories = int(stats["total_memories"])  # type: ignore[arg-type]
    saved_today = int(stats["saved_today"])  # type: ignore[arg-type]

    noun = "memory" if total_memories == 1 else "memories"
    today_note = f" ({saved_today} added today)" if saved_today > 0 else ""
    render_page_header(
        "OVERVIEW",
        f"{_time_greeting()}",
        f"Your Second Brain currently stores {total_memories} {noun}{today_note}.",
    )

    kpis = [
        ("brain", "Total Memories", total_memories, COLORS["accent"]),
        ("sparkles", "Saved Today", saved_today, "#38BDF8"),
        ("text", "Text Notes", by_source.get("text", 0), "#34D399"),
        ("audio", "Audio Notes", by_source.get("audio", 0), "#A78BFA"),
        ("image", "Images (OCR)", by_source.get("image", 0), "#FBBF24"),
        ("pdf", "PDF Docs", by_source.get("pdf", 0), "#F472B6"),
    ]
    kpi_html = "".join(
        _kpi_card_html(icon_name, label, val, accent)
        for icon_name, label, val, accent in kpis
    )
    st.markdown(f"<div class='rm-kpi-grid'>{kpi_html}</div>", unsafe_allow_html=True)

    # Quick Actions (natural width horizontal group so labels never truncate)
    with st.container(horizontal=True, wrap=True, gap="small"):
        st.button(
            "Ask RecallMe AI",
            key="dash_qa_chat",
            icon=":material/chat:",
            type="primary",
            width="content",
            on_click=_go_to_page,
            args=("Ask RecallMe AI",),
        )
        st.button(
            "Add Memory",
            key="dash_qa_add",
            icon=":material/add_circle_outline:",
            width="content",
            on_click=_go_to_page,
            args=("Add Memory",),
        )
        st.button(
            "All Memories",
            key="dash_qa_all",
            icon=":material/library_books:",
            width="content",
            on_click=_go_to_page,
            args=("All Memories",),
        )
        st.button(
            "Daily Summary",
            key="dash_qa_daily",
            icon=":material/calendar_today:",
            width="content",
            on_click=_go_to_page,
            args=("Daily Summary",),
        )
        st.button(
            "Memory Timeline",
            key="dash_qa_timeline",
            icon=":material/timeline:",
            width="content",
            on_click=_go_to_page,
            args=("Memory Timeline",),
        )
        st.button(
            "Knowledge Graph",
            key="dash_qa_kg",
            icon=":material/hub:",
            width="content",
            on_click=_go_to_page,
            args=("Knowledge Graph",),
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    if total_memories == 0:
        with st.container(border=True):
            render_empty_state(
                "brain",
                "No memories saved yet",
                "Capture your first text note, voice memo, image screenshot, or PDF document "
                "to unlock semantic search, daily summaries, and grounded Q&A.",
            )
            _, btn_col, _ = st.columns([1.2, 1.4, 1.2])
            with btn_col:
                st.button(
                    "Add Your First Memory",
                    icon=":material/add:",
                    type="primary",
                    width="stretch",
                    on_click=_go_to_page,
                    args=("Add Memory",),
                )
        return

    chart_col1, chart_col2 = st.columns(2, gap="large")

    with chart_col1:
        with st.container(border=True):
            st.markdown("#### Category Distribution")
            if by_category:
                df_categories = pd.DataFrame(
                    {
                        "Category": list(by_category.keys()),
                        "Memories": list(by_category.values()),
                    }
                )
                st.bar_chart(df_categories.set_index("Category"), color=COLORS["accent"])
            else:
                st.caption("No categorized memories yet.")

    with chart_col2:
        with st.container(border=True):
            st.markdown("#### Memory Activity (Last 14 Days)")
            activity_rows = get_memory_activity(days=14)
            df_activity = pd.DataFrame(activity_rows)
            if not df_activity.empty:
                st.bar_chart(df_activity.set_index("date")["count"], color="#38BDF8")

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    insights = get_personal_insights(limit=6)
    tl_stats = insights["timeline_stats"]

    with st.container(border=True):
        ins_l, ins_r = st.columns([3.5, 1.5], vertical_alignment="center")
        with ins_l:
            st.markdown("#### Personal Insights")
        with ins_r:
            st.button(
                "Explore Graph",
                key="dash_open_kg_btn",
                icon=":material/hub:",
                width="stretch",
                on_click=_go_to_page,
                args=("Knowledge Graph",),
            )

        ic1, ic2, ic3 = st.columns(3, gap="large")
        with ic1:
            st.markdown("**Top Technologies**")
            if insights["top_technologies"]:
                st.dataframe(
                    pd.DataFrame(insights["top_technologies"]).rename(
                        columns={"name": "Technology", "mentions": "Memories"}
                    ),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("No technology entities recorded yet.")

        with ic2:
            st.markdown("**Frequently Mentioned People**")
            if insights["top_people"]:
                st.dataframe(
                    pd.DataFrame(insights["top_people"]).rename(
                        columns={"name": "Person", "mentions": "Memories"}
                    ),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("No people recorded yet.")

        with ic3:
            st.markdown("**Active Projects**")
            if insights["active_projects"]:
                st.dataframe(
                    pd.DataFrame(insights["active_projects"]).rename(
                        columns={"name": "Project", "mentions": "Memories"}
                    ),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("No project entities recorded yet.")

        if insights["knowledge_areas"]:
            top_area = insights["knowledge_areas"][0]
            st.caption(
                f"Top Knowledge Area: **{top_area['category']}** ({top_area['memories']} saved memory item(s)) • "
                f"Saved Relationships: **{insights['total_relationships']}**"
            )

        if insights["recent_relationships"]:
            st.markdown("**Recent Memory Relationships**")
            for rel in insights["recent_relationships"][:4]:
                conf_pct = round(float(rel["confidence"]) * 100)
                st.markdown(
                    f"- **{html.escape(rel['source_title'])}** → `{html.escape(rel['relationship_type'])}` "
                    f"({conf_pct}%) → **{html.escape(rel['target_title'])}**"
                )

        if insights["recently_connected_memories"]:
            connected_titles = ", ".join(
                f"#{m['memory_id']} {m['title']}" for m in insights["recently_connected_memories"][:5]
            )
            st.caption(f"Recently Connected Memories: {connected_titles}")

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        tl_head_l, tl_head_r = st.columns([3.5, 1.5], vertical_alignment="center")
        with tl_head_l:
            st.markdown("#### Personal History & Timeline")
        with tl_head_r:
            st.button(
                "Open Timeline",
                key="dash_open_timeline_btn",
                icon=":material/timeline:",
                width="stretch",
                on_click=_go_to_page,
                args=("Memory Timeline",),
            )

        tm1, tm2, tm3 = st.columns(3, gap="medium")
        tm1.metric("Total Timeline Events", int(tl_stats["total_events"]))
        tm2.metric("Dated Events", int(tl_stats["dated_events"]))
        tm3.metric("Event Categories", len(tl_stats["events_by_category"]))

        if int(tl_stats["total_events"]) == 0:
            st.caption(
                "No timeline events recorded yet. Save new notes with dates/milestones or open Memory Timeline to extract/add events."
            )
        else:
            ev_col1, ev_col2 = st.columns(2, gap="large")
            with ev_col1:
                st.markdown("**Events by Category**")
                cat_rows = [
                    {"Category": cat, "Events": cnt}
                    for cat, cnt in tl_stats["events_by_category"].items()
                ]
                st.dataframe(pd.DataFrame(cat_rows), hide_index=True, width="stretch")
            with ev_col2:
                st.markdown("**Learning Activity Over Time**")
                learn_rows = tl_stats["learning_activity"]
                if learn_rows:
                    st.dataframe(
                        pd.DataFrame(learn_rows).rename(
                            columns={"period": "Period", "events": "Learning / Project Events"}
                        ),
                        hide_index=True,
                        width="stretch",
                    )
                else:
                    st.caption("No Learning, Course, or Project timeline events recorded yet.")

            st.markdown("**Recent Historical Events**")
            for item in tl_stats["recent_events"]:
                ev = item["event"]
                mem = item["memory"]
                st.markdown(
                    f"- **{html.escape(ev.event_title)}** (`{html.escape(ev.event_category)}`) — "
                    f"Event Date: `{html.escape(item['event_date_display'])}` • "
                    f"Memory Saved: `{html.escape(format_timestamp(mem.created_at))}` "
                    f"(from _{html.escape(mem.title)}_)"
                )

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Recent Memories")
    recent_memories = list_memories(limit=5)
    for mem in recent_memories:
        render_memory_card(mem, key_prefix="dash")
