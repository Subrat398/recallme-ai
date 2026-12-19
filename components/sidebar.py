"""Professional dark application shell sidebar for RecallMe AI."""

from __future__ import annotations

import streamlit as st

from components.theme import COLORS, svg_icon
from services.rag_service import delete_conversation, list_conversations
from utils.helpers import truncate_text

# Navigation pages (Ask RecallMe AI is primary)
NAV_PAGES: list[tuple[str, str]] = [
    ("Ask RecallMe AI", "Ask RecallMe AI"),
    ("Dashboard", "Dashboard"),
    ("Add Memory", "Add Memory"),
    ("Search Memories", "Search Memories"),
    ("All Memories", "All Memories"),
    ("Daily Summary", "Daily Summary"),
    ("Memory Timeline", "Memory Timeline"),
    ("Knowledge Graph", "Knowledge Graph"),
    ("Related Memories", "Related Memories"),
    ("Settings", "Settings"),
]


def _start_new_chat() -> None:
    """Open Ask RecallMe AI in a fresh isolated conversation without deleting saved chats."""
    st.session_state.current_page = "Ask RecallMe AI"
    st.session_state.active_conversation_id = None
    st.session_state.chat_focus_id = None


def _open_conversation(conversation_id: int) -> None:
    """Switch Ask RecallMe AI to continue the selected saved conversation."""
    st.session_state.current_page = "Ask RecallMe AI"
    st.session_state.active_conversation_id = conversation_id
    st.session_state.chat_focus_id = conversation_id


def _remove_conversation(conversation_id: int) -> None:
    """Delete a conversation and reset active selection if needed."""
    delete_conversation(conversation_id)
    if st.session_state.get("active_conversation_id") == conversation_id:
        st.session_state.active_conversation_id = None
        st.session_state.chat_focus_id = None


def render_sidebar(total_memories: int, saved_today: int) -> str:
    """Render the compact dark sidebar shell and return the selected page key."""
    recent_convs = list_conversations(limit=8)
    active_conv_id = st.session_state.get("active_conversation_id")

    with st.sidebar:
        brand_icon = svg_icon("brain", size=19, color=COLORS["accent"])
        st.markdown(
            f"""
            <div class="rm-brand">
                <span class="rm-brand-badge">{brand_icon}</span>
                <div>
                    <div class="rm-brand-title">RecallMe AI</div>
                    <div class="rm-brand-sub">Your Second Brain</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button(
            "New Chat",
            key="sidebar_new_chat",
            icon=":material/add:",
            type="primary",
            width="stretch",
            on_click=_start_new_chat,
        )

        st.markdown("<div class='rm-nav-label'>Workspace</div>", unsafe_allow_html=True)

        page_keys = [key for key, _ in NAV_PAGES]
        page_labels = {key: label for key, label in NAV_PAGES}

        if (
            "current_page" not in st.session_state
            or st.session_state.current_page not in page_keys
        ):
            st.session_state.current_page = "Ask RecallMe AI"

        selected_page = st.radio(
            "Navigation",
            options=page_keys,
            format_func=lambda key: page_labels[key],
            key="current_page",
            label_visibility="collapsed",
        )

        st.markdown("<div class='rm-sidebar-divider'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='rm-nav-label'>Recent Chats</div>",
            unsafe_allow_html=True,
        )

        if not recent_convs:
            st.markdown(
                "<div class='rm-sidebar-empty'>No recent conversations yet.</div>",
                unsafe_allow_html=True,
            )
        else:
            for conv in recent_convs[:6]:
                is_active = active_conv_id == conv.id and selected_page == "Ask RecallMe AI"
                label = truncate_text(conv.title, max_chars=26)
                open_col, del_col = st.columns([4.6, 1.0], gap="small")
                with open_col:
                    st.button(
                        label,
                        key=f"sidebar_chat_{conv.id}",
                        icon=":material/chat_bubble_outline:",
                        type="primary" if is_active else "secondary",
                        width="stretch",
                        on_click=_open_conversation,
                        args=(conv.id,),
                    )
                with del_col:
                    st.button(
                        "",
                        key=f"sidebar_del_conv_{conv.id}",
                        icon=":material/delete_outline:",
                        help="Delete conversation",
                        width="stretch",
                        on_click=_remove_conversation,
                        args=(conv.id,),
                    )

        st.markdown("<div class='rm-sidebar-divider'></div>", unsafe_allow_html=True)

        user_svg = svg_icon("user", size=14, color=COLORS["accent"])
        lock_svg = svg_icon("lock", size=12, color=COLORS["muted"])
        st.markdown(
            f"""
            <div class="rm-profile-card">
                <div class="rm-profile-left">
                    <span class="rm-avatar">{user_svg}</span>
                    <div>
                        <div class="rm-profile-name">Local Workspace</div>
                        <div class="rm-profile-meta">{lock_svg} Single-user • +{saved_today} today</div>
                    </div>
                </div>
                <span class="rm-profile-count" title="Total saved memories">{total_memories}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_page
