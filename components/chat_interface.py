"""ChatGPT-inspired conversational RAG experience for Ask RecallMe AI."""

from __future__ import annotations

import html
import os
import streamlit as st
import streamlit.components.v1 as components

from components.duplicate_review import queue_or_save_memory, render_duplicate_review_panel
from components.theme import COLORS, format_retrieval_badges, svg_icon
from components.voice_chat import render_voice_chat
from services.rag_service import (
    SourceReference,
    ask_recallme,
    clear_chat_history,
    generate_suggested_questions,
    list_chat_history,
)
from utils import config
from utils.config import DEFAULT_CATEGORIES
from utils.helpers import suggest_category


_SUGGESTED_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "Learning & Courses",
        "Which Python course did my friend recommend?",
        ":material/school:",
    ),
    (
        "Reading List",
        "Which book did I want to purchase?",
        ":material/menu_book:",
    ),
    (
        "Deadlines & Tasks",
        "What was the deadline mentioned in my notes?",
        ":material/event_upcoming:",
    ),
    (
        "Conversations",
        "What did I discuss with my teacher last week?",
        ":material/forum:",
    ),
)


def _queue_question(question: str) -> None:
    """Queue a question to execute cleanly on the next render."""
    st.session_state.queued_rag_question = question


def _go_to_add_memory() -> None:
    """Navigate to the multimodal Add Memory page."""
    st.session_state.current_page = "Add Memory"


def _scroll_to_latest() -> None:
    """Gently auto-scroll the conversation viewport to the latest message."""
    components.html(
        """
        <script>
        try {
            const doc = window.parent.document;
            const anchor = doc.getElementById("rm-chat-bottom-anchor");
            if (anchor) {
                anchor.scrollIntoView({ behavior: "smooth", block: "end" });
            }
        } catch (e) {}
        </script>
        """,
        height=0,
    )


def _render_sources(
    sources: list[SourceReference],
    *,
    chat_id: int | None = None,
) -> None:
    """Display evidence assessment, reasoning chains, source citations, and related memory previews."""
    evidence = (
        st.session_state.get("chat_evidence", {}).get(chat_id)
        if chat_id is not None
        else None
    )
    chains = (
        st.session_state.get("chat_chains", {}).get(chat_id, [])
        if chat_id is not None
        else []
    )
    related_previews = (
        st.session_state.get("chat_related_previews", {}).get(chat_id, [])
        if chat_id is not None
        else []
    )

    if not sources and not evidence:
        return

    if evidence is not None and getattr(evidence, "evidence_level", "None") != "None":
        ev_lvl = str(evidence.evidence_level)
        direct_cnt = len(getattr(evidence, "direct_memory_ids", []))
        inferred_cnt = len(getattr(evidence, "inferred_links", []))
        with st.expander(
            f"Evidence & Confidence ({ev_lvl} support • {direct_cnt} direct, {inferred_cnt} linked)",
            expanded=bool(chains or getattr(evidence, "incomplete_notes", [])),
        ):
            st.caption(
                "Factual evidence level reflects saved memory support only and is separate "
                "from semantic similarity, RRF, and cross-encoder rerank scores."
            )
            if chains:
                st.markdown("**Multi-Hop Reasoning Path**")
                for chain in chains:
                    st.markdown(f"- `{chain}`")
            if getattr(evidence, "incomplete_notes", None):
                st.warning(" • ".join(evidence.incomplete_notes))

    if sources:
        with st.expander(f"Sources ({len(sources)} retrieved)", expanded=True):
            st.markdown(
                "<div class='rm-evidence-header'>Retrieved Personal Memory Evidence</div>",
                unsafe_allow_html=True,
            )
            file_svg = svg_icon("text", size=14, color=COLORS["accent"])
            for src in sources:
                badges_html = format_retrieval_badges(
                    retrieval_sources=src.retrieval_sources,
                    semantic_score=src.score,
                    rrf_score=src.rrf_score,
                    rerank_score=src.rerank_score,
                    reranked=src.reranked,
                )

                safe_title = html.escape(src.title)
                safe_cat = html.escape(src.category)
                safe_date = html.escape(src.created_display)
                safe_snippet = html.escape(src.snippet) if src.snippet else ""

                ev_label = "Direct Memory" if src.evidence_type == "direct" else (
                    "Low-Confidence Inference"
                    if src.evidence_type == "low_confidence_relationship"
                    else f"Hop #{src.hop_depth} ({src.evidence_type})"
                )
                snippet_html = (
                    f"<div class='rm-source-snippet'>{safe_snippet}</div>"
                    if safe_snippet
                    else ""
                )
                event_dates_html = ""
                if getattr(src, "event_dates", None):
                    safe_ev_dates = html.escape(" | ".join(src.event_dates[:2]))
                    event_dates_html = (
                        f"<div class='rm-source-meta'>Timeline Event: {safe_ev_dates}</div>"
                    )
                st.markdown(
                    f"<div class='rm-source-card'>"
                    f"<div class='rm-source-top'>"
                    f"<span class='rm-source-title'>{file_svg} {safe_title}</span>"
                    f"<span style='display:inline-flex;gap:0.3rem;flex-wrap:wrap;'>"
                    f"<span class='rm-badge rm-badge-cat'>{html.escape(ev_label)}</span>"
                    f"{badges_html}</span>"
                    f"</div>"
                    f"<div class='rm-source-meta'>{safe_cat} • Memory Saved: {safe_date}</div>"
                    f"{event_dates_html}"
                    f"{snippet_html}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    if related_previews:
        with st.expander(f"Related Memory Previews ({len(related_previews)})", expanded=False):
            for prev in related_previews:
                p_col1, p_col2 = st.columns([3.5, 1.0], vertical_alignment="center")
                with p_col1:
                    conf_pct = round(float(prev["confidence"]) * 100)
                    st.markdown(
                        f"**#{prev['memory_id']} {html.escape(prev['title'])}** "
                        f"(`{html.escape(prev['relationship_type'])}` • {conf_pct}%)"
                    )
                    st.caption(prev["explanation"])
                with p_col2:
                    if st.button(
                        "Open",
                        key=f"chat_rel_open_{chat_id}_{prev['memory_id']}",
                        icon=":material/visibility:",
                        width="stretch",
                    ):
                        st.session_state.open_memory_dialog_id = int(prev["memory_id"])
                        st.rerun()


def _is_api_key_ready() -> bool:
    """Check whether a non-placeholder Gemini API key is configured."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    effective_key = env_key or config.GEMINI_API_KEY
    return bool(effective_key) and effective_key != "your_gemini_api_key_here"


def _render_quick_attach_popover() -> None:
    """Provide quick text capture with shared duplicate detection and multimodal link."""
    if st.session_state.pop("reset_quick_attach_form", False):
        st.session_state.quick_attach_title = ""
        st.session_state.quick_attach_body = ""
        st.session_state.quick_attach_cat = "Important Information"

    with st.popover("Attach", icon=":material/attach_file:"):
        st.markdown("**Quick Save Memory**")
        q_title = st.text_input(
            "Title",
            key="quick_attach_title",
            placeholder="e.g., Course recommended by friend",
        )
        q_body = st.text_area(
            "Note",
            key="quick_attach_body",
            height=90,
            placeholder="Save a quick note and index it for retrieval...",
        )
        q_cat = st.selectbox(
            "Category",
            options=DEFAULT_CATEGORIES,
            index=DEFAULT_CATEGORIES.index("Important Information"),
            key="quick_attach_cat",
        )
        if st.button("Save Note", key="quick_attach_save", type="primary", width="stretch"):
            try:
                chosen_cat = (
                    q_cat
                    if q_cat != "Important Information"
                    else suggest_category(q_body, q_title)
                )
                saved = queue_or_save_memory(
                    {
                        "source_type": "text",
                        "title": q_title,
                        "content": q_body,
                        "category": chosen_cat,
                    },
                    origin="quick_save",
                )
                if saved is not None:
                    st.session_state.reset_quick_attach_form = True
                    st.session_state.quick_save_notice = (
                        "success",
                        f"Saved memory #{saved.id} ({saved.category}).",
                    )
                    st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        st.divider()
        st.caption("Upload Voice, Image (OCR), or PDF:")
        st.button(
            "Open Multimodal Upload",
            key="quick_open_add_memory",
            icon=":material/upload_file:",
            width="stretch",
            on_click=_go_to_add_memory,
        )


def render_chat_interface() -> None:
    """Render the primary Ask RecallMe AI conversational interface."""
    active_model = os.getenv("GEMINI_MODEL", "").strip() or config.GEMINI_MODEL

    if "chat_sources" not in st.session_state:
        st.session_state.chat_sources = {}
    if "chat_rewrites" not in st.session_state:
        st.session_state.chat_rewrites = {}
    if "chat_evidence" not in st.session_state:
        st.session_state.chat_evidence = {}
    if "chat_chains" not in st.session_state:
        st.session_state.chat_chains = {}
    if "chat_followups" not in st.session_state:
        st.session_state.chat_followups = {}
    if "chat_related_previews" not in st.session_state:
        st.session_state.chat_related_previews = {}
    if "active_conversation_id" not in st.session_state:
        st.session_state.active_conversation_id = None
    if "chat_input_mode" not in st.session_state:
        st.session_state.chat_input_mode = "text"
    if not config.VOICE_ENABLED and st.session_state.chat_input_mode == "voice":
        st.session_state.chat_input_mode = "text"
    if "rag_top_k" not in st.session_state:
        st.session_state.rag_top_k = 5
    if "rag_min_score" not in st.session_state:
        st.session_state.rag_min_score = 25

    key_ready = _is_api_key_ready()

    # Compact top bar using natural-width horizontal layout (prevents label clipping)
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        gap="small",
    ):
        dot_color = COLORS["accent"] if key_ready else COLORS["warning"]
        label = (
            f"Gemini • {html.escape(active_model)}"
            if key_ready
            else "Gemini Key Required"
        )
        st.markdown(
            f"<div class='rm-chat-topbar'>"
            f"<span class='rm-model-pill'>"
            f"<span class='rm-status-dot' style='background:{dot_color};'></span>"
            f"{label}"
            f"</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            if config.VOICE_ENABLED:
                in_voice = st.session_state.get("chat_input_mode") == "voice"
                if st.button(
                    "Text" if in_voice else "Voice",
                    key="toggle_voice_mode_btn",
                    icon=":material/chat:" if in_voice else ":material/mic:",
                    type="primary" if in_voice else "secondary",
                    width="content",
                    help="Switch between Voice Conversation and Text Chat",
                ):
                    st.session_state.chat_input_mode = "text" if in_voice else "voice"
                    st.rerun()
            _render_quick_attach_popover()
            with st.popover("Tune", icon=":material/tune:"):
                st.slider(
                    "Max sources",
                    min_value=1,
                    max_value=10,
                    key="rag_top_k",
                )
                st.slider(
                    "Min match (%)",
                    min_value=0,
                    max_value=80,
                    step=5,
                    key="rag_min_score",
                )
            if st.button(
                "Clear",
                icon=":material/delete_sweep:",
                width="content",
                help="Delete active conversation",
            ):
                active_conv_id = st.session_state.get("active_conversation_id")
                clear_chat_history(conversation_id=active_conv_id)
                st.session_state.active_conversation_id = None
                st.session_state.chat_focus_id = None
                if active_conv_id is None:
                    st.session_state.chat_sources = {}
                    st.session_state.chat_rewrites = {}
                    st.session_state.chat_evidence = {}
                    st.session_state.chat_chains = {}
                    st.session_state.chat_followups = {}
                    st.session_state.chat_related_previews = {}
                st.session_state.voice_tts_audio_cache = {}
                st.session_state.voice_playing_chat_id = None
                st.toast("Conversation cleared.")
                st.rerun()

    if not key_ready:
        st.warning(
            "Gemini API key is not configured. Add `GEMINI_API_KEY` to `.env` to generate answers from retrieved memories."
        )

    quick_notice = st.session_state.pop("quick_save_notice", None)
    if quick_notice:
        n_level, n_msg = quick_notice
        if n_level == "success":
            st.success(n_msg)
        else:
            st.info(n_msg)

    render_duplicate_review_panel(origin_filter="quick_save")

    if config.VOICE_ENABLED and st.session_state.get("chat_input_mode") == "voice":
        render_voice_chat(render_sources_fn=_render_sources, key_ready=key_ready)
        return

    # Bottom sticky composer (Enter to send, Shift+Enter for new line)
    typed_question = st.chat_input("Message RecallMe AI...")
    queued_question = st.session_state.pop("queued_rag_question", None)
    active_question = typed_question or queued_question

    pending_error: str | None = None
    failed_question: str | None = None

    if active_question:
        with st.spinner("Searching saved memories and generating grounded answer..."):
            rag_response = ask_recallme(
                question=active_question,
                top_k=int(st.session_state.rag_top_k),
                min_score=int(st.session_state.rag_min_score) / 100.0,
                conversation_id=st.session_state.get("active_conversation_id"),
            )

        if rag_response.error:
            pending_error = rag_response.error
            failed_question = rag_response.question
        elif rag_response.chat_id is not None:
            st.session_state.active_conversation_id = rag_response.conversation_id
            st.session_state.chat_sources[rag_response.chat_id] = rag_response.sources
            st.session_state.chat_evidence[rag_response.chat_id] = rag_response.evidence
            st.session_state.chat_chains[rag_response.chat_id] = rag_response.reasoning_chains
            st.session_state.chat_followups[rag_response.chat_id] = rag_response.followup_suggestions
            st.session_state.chat_related_previews[rag_response.chat_id] = rag_response.related_previews
            if rag_response.was_rewritten and rag_response.rewritten_question:
                st.session_state.chat_rewrites[rag_response.chat_id] = (
                    rag_response.rewritten_question
                )
            st.session_state.chat_focus_id = rag_response.chat_id
            st.session_state.just_answered_chat = True
            st.rerun()

    active_conv_id = st.session_state.get("active_conversation_id")
    visible_history = (
        list_chat_history(limit=50, conversation_id=active_conv_id)
        if active_conv_id is not None
        else []
    )

    # Centered welcome empty state
    if not visible_history and not pending_error:
        emblem_svg = svg_icon("brain", size=26, color=COLORS["accent"])
        st.markdown(
            f"""
            <div class="rm-chat-welcome">
                <div class="rm-welcome-emblem">{emblem_svg}</div>
                <h1 class="rm-welcome-title">Your second brain, ready when you are.</h1>
                <p class="rm-welcome-sub">
                    Ask anything about the information you've saved.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        suggested = generate_suggested_questions(limit=4)
        row1 = st.columns(2, gap="medium")
        row2 = st.columns(2, gap="medium")
        slots = [row1[0], row1[1], row2[0], row2[1]]
        for idx, (category_label, prompt_text, mat_icon) in enumerate(suggested):
            with slots[idx]:
                st.button(
                    f"**{category_label}**\n\n{prompt_text}",
                    key=f"rag_ex_{idx}",
                    icon=mat_icon,
                    width="stretch",
                    on_click=_queue_question,
                    args=(prompt_text,),
                )
        return

    # Centered ChatGPT-style conversation stream
    _, stream_col, _ = st.columns([0.06, 0.88, 0.06])
    with stream_col:
        for idx, msg in enumerate(visible_history):
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(msg.question)
            with st.chat_message("assistant", avatar=":material/psychology:"):
                rewritten_q = st.session_state.chat_rewrites.get(msg.id)
                if rewritten_q:
                    st.caption(f"Searched as: {rewritten_q}")
                st.markdown(msg.answer)
                sources = st.session_state.chat_sources.get(msg.id, [])
                _render_sources(sources, chat_id=msg.id)

                if idx == len(visible_history) - 1:
                    followups = st.session_state.get("chat_followups", {}).get(msg.id, [])
                    if followups:
                        st.caption("Suggested follow-ups:")
                        with st.container(horizontal=True, wrap=True, gap="small"):
                            for f_idx, f_prompt in enumerate(followups):
                                st.button(
                                    f_prompt,
                                    key=f"rag_fu_{msg.id}_{f_idx}",
                                    icon=":material/arrow_forward:",
                                    width="content",
                                    on_click=_queue_question,
                                    args=(f_prompt,),
                                )

        if pending_error:
            if failed_question:
                with st.chat_message("user", avatar=":material/person:"):
                    st.markdown(failed_question)
            st.markdown(
                f"""
                <div class="rm-error-card">
                    <div class="rm-error-title">Unable to generate response</div>
                    <div class="rm-error-body">{html.escape(pending_error)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if failed_question:
                st.button(
                    "Retry Question",
                    key="rag_retry_btn",
                    icon=":material/refresh:",
                    on_click=_queue_question,
                    args=(failed_question,),
                )

        st.markdown("<div id='rm-chat-bottom-anchor'></div>", unsafe_allow_html=True)

    if st.session_state.pop("just_answered_chat", False):
        _scroll_to_latest()
