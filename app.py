"""RecallMe AI – Your Second Brain (Streamlit Application Entry Point)."""

from __future__ import annotations

from datetime import date, timedelta
import os
import pandas as pd
import streamlit as st

from components.chat_interface import render_chat_interface
from components.connections_view import render_related_memories_page
from components.dashboard import render_dashboard
from components.duplicate_review import queue_or_save_memory, render_duplicate_review_panel
from components.knowledge_graph_view import render_knowledge_graph_page
from components.memory_cards import render_memory_card, show_memory_details_dialog
from components.sidebar import render_sidebar
from components.timeline_view import render_memory_timeline_page
from components.theme import (
    COLORS,
    inject_global_styles,
    render_empty_state,
    render_page_header,
)
from database.db import init_db
from services.audio_service import save_audio_memory, transcribe_audio_bytes
from services.document_service import extract_text_from_pdf_bytes, save_pdf_memory
from services.embedding_service import get_vector_store_stats, rebuild_vector_index
from services.llm_service import check_gemini_connection
from services.memory_service import (
    backfill_smart_metadata,
    create_memory,
    generate_daily_summary,
    get_memory_by_id,
    get_memory_stats,
    list_all_tags,
    list_memories,
)
from services.ocr_service import extract_text_from_image_bytes, save_image_memory
from services.search_service import hybrid_search
from utils.config import (
    APP_NAME,
    DATABASE_PATH,
    DEFAULT_CATEGORIES,
    ENV_FILE_PATH,
    GEMINI_MODEL,
    LLM_PROVIDER,
    MAX_UPLOAD_SIZE_MB,
    SOURCE_TYPES,
    is_gemini_configured,
)
from utils.helpers import suggest_category


def _render_text_memory_tab() -> None:
    """Render the Text Memory tab inside Add Memory."""
    if "add_title" not in st.session_state:
        st.session_state.add_title = ""
    if "add_content" not in st.session_state:
        st.session_state.add_content = ""
    if "add_category" not in st.session_state:
        st.session_state.add_category = "Important Information"
    if "add_person" not in st.session_state:
        st.session_state.add_person = ""
    if "add_tags" not in st.session_state:
        st.session_state.add_tags = ""
    if "add_summary" not in st.session_state:
        st.session_state.add_summary = ""

    if st.session_state.pop("reset_add_form", False):
        st.session_state.add_title = ""
        st.session_state.add_content = ""
        st.session_state.add_category = "Important Information"
        st.session_state.add_person = ""
        st.session_state.add_tags = ""
        st.session_state.add_summary = ""

    with st.container(border=True):
        title = st.text_input(
            "Title *",
            key="add_title",
            placeholder="e.g., Python course recommended by Rohan",
        )
        content = st.text_area(
            "Memory Content *",
            key="add_content",
            height=160,
            placeholder=(
                "Write what you want to remember... e.g., Today Rohan recommended the "
                "'100 Days of Code: Python' course on Udemy for building real projects."
            ),
        )

        suggest_col, _ = st.columns([1.8, 3])
        with suggest_col:
            if st.button(
                "Suggest Category",
                icon=":material/auto_awesome:",
                width="stretch",
            ):
                if not title.strip() and not content.strip():
                    st.warning("Enter a title or note content first to suggest a category.")
                else:
                    suggested = suggest_category(content, title)
                    st.session_state.add_category = suggested
                    st.toast(f"Suggested category: {suggested}")
                    st.rerun()

        col1, col2 = st.columns(2)
        with col1:
            category = st.selectbox(
                "Category",
                options=DEFAULT_CATEGORIES,
                key="add_category",
            )
        with col2:
            person = st.text_input(
                "Person / People (optional)",
                key="add_person",
                placeholder="e.g., Rohan, Mom, Prof. Mehta",
            )

        tags = st.text_input(
            "Tags (comma-separated, optional)",
            key="add_tags",
            placeholder="e.g., python, course, recommendation",
        )
        summary = st.text_input(
            "Short Summary (optional — auto-generated from your note if blank)",
            key="add_summary",
            placeholder="Leave blank to automatically create a concise summary",
        )

        if st.button(
            "Save Memory",
            icon=":material/save:",
            type="primary",
        ):
            try:
                with st.spinner("Checking for duplicates and saving memory..."):
                    saved_memory = queue_or_save_memory(
                        {
                            "source_type": "text",
                            "title": title,
                            "content": content,
                            "category": category,
                            "person": person,
                            "tags": tags,
                            "summary": summary,
                        },
                        origin="add_memory",
                    )
                if saved_memory is not None:
                    st.success(
                        f"Saved memory **#{saved_memory.id}: {saved_memory.title}** "
                        f"under **{saved_memory.category}**."
                    )
                    with st.expander("Saved record preview", expanded=True):
                        st.write(f"**Summary:** {saved_memory.summary}")
                        if saved_memory.tags:
                            st.write(f"**Tags:** {', '.join(saved_memory.tags)}")
                        if saved_memory.entities:
                            flat_entities = [
                                val for vals in saved_memory.entities.values() for val in vals
                            ]
                            if flat_entities:
                                st.write(f"**Extracted Entities:** {', '.join(dict.fromkeys(flat_entities))}")
                        if saved_memory.person:
                            st.write(f"**Person:** {saved_memory.person}")
                    st.session_state.reset_add_form = True
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected error while saving memory: {exc}")


def _populate_upload_draft(prefix: str, extracted_data: dict[str, object], text_key: str) -> None:
    """Populate review/edit session state keys from extraction results."""
    st.session_state[f"{prefix}_title"] = str(extracted_data.get("suggested_title", ""))
    st.session_state[f"{prefix}_text"] = str(extracted_data.get(text_key, ""))
    # Leave summary blank by default so smart AI enrichment runs cleanly on save
    st.session_state[f"{prefix}_summary"] = ""
    suggested_cat = str(extracted_data.get("suggested_category", "Important Information"))
    st.session_state[f"{prefix}_category"] = (
        suggested_cat if suggested_cat in DEFAULT_CATEGORIES else "Important Information"
    )
    st.session_state[f"{prefix}_person"] = ""
    st.session_state[f"{prefix}_tags"] = ""
    st.session_state[f"{prefix}_ready"] = True


def _clear_upload_draft(prefix: str) -> None:
    """Reset extracted draft fields for a specific upload tab."""
    for suffix in (
        "sig",
        "title",
        "text",
        "summary",
        "category",
        "person",
        "tags",
        "ready",
        "pages",
        "warning",
        "saved_sig",
    ):
        st.session_state.pop(f"{prefix}_{suffix}", None)


def _render_reviewed_upload_fields(
    prefix: str,
    text_label: str,
    person_help: str = "",
) -> tuple[str, str, str, str, str, str]:
    """Render shared editable metadata fields for extracted Audio, Image, or PDF content."""
    title = st.text_input("Title *", key=f"{prefix}_title")
    extracted_text = st.text_area(text_label, key=f"{prefix}_text", height=180)

    col1, col2 = st.columns(2)
    with col1:
        category = st.selectbox(
            "Category",
            options=DEFAULT_CATEGORIES,
            key=f"{prefix}_category",
        )
    with col2:
        person = st.text_input(
            "Person / People (optional)",
            key=f"{prefix}_person",
            placeholder="e.g., Rohan, Prof. Mehta",
            help=person_help or None,
        )

    tags = st.text_input(
        "Tags (comma-separated, optional)",
        key=f"{prefix}_tags",
        placeholder="e.g., notes, lecture, receipt",
    )
    summary = st.text_input(
        "Summary (leave blank to auto-generate)",
        key=f"{prefix}_summary",
    )
    return title, extracted_text, category, person, tags, summary


def _render_audio_memory_tab() -> None:
    """Render the Voice / Audio upload and Whisper transcription tab."""
    with st.container(border=True):
        st.caption(
            f"Supported formats: WAV, MP3, M4A (max {MAX_UPLOAD_SIZE_MB} MB). "
            "Transcription runs locally using OpenAI Whisper."
        )
        uploaded = st.file_uploader(
            "Upload an audio recording",
            type=["wav", "mp3", "m4a"],
            key="audio_uploader",
        )
        if uploaded is None:
            return

        file_bytes = uploaded.getvalue()
        file_sig = f"{uploaded.name}:{len(file_bytes)}"
        size_kb = len(file_bytes) / 1024.0
        st.caption(f"Selected file: **{uploaded.name}** ({size_kb:.1f} KB)")

        if st.session_state.get("audio_sig") != file_sig:
            _clear_upload_draft("audio")
            st.session_state.audio_sig = file_sig

        st.audio(file_bytes)

        if st.button(
            "Transcribe Audio",
            icon=":material/mic:",
            type="primary",
        ):
            try:
                with st.spinner("Transcribing audio locally with Whisper..."):
                    result = transcribe_audio_bytes(uploaded.name, file_bytes)
                _populate_upload_draft("audio", result, text_key="transcript")
                st.success("Transcription complete. Review and edit below before saving.")
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get("audio_ready"):
            st.divider()
            title, transcript, category, person, tags, summary = _render_reviewed_upload_fields(
                prefix="audio",
                text_label="Transcript Preview (editable) *",
            )
            already_saved = st.session_state.get("audio_saved_sig") == file_sig
            if already_saved:
                st.info("This audio file has already been saved. Upload a new file to add another.")
            elif st.button(
                "Save Audio Memory",
                icon=":material/save:",
                type="primary",
            ):
                try:
                    with st.spinner("Checking for duplicates and saving audio memory..."):
                        saved = queue_or_save_memory(
                            {
                                "source_type": "audio",
                                "filename": uploaded.name,
                                "file_bytes": file_bytes,
                                "title": title,
                                "content": transcript,
                                "extracted_text": transcript,
                                "category": category,
                                "person": person,
                                "tags": tags,
                                "summary": summary,
                            },
                            origin="add_memory",
                        )
                    if saved is not None:
                        st.session_state.audio_saved_sig = file_sig
                        st.session_state.audio_ready = False
                        st.success(
                            f"Saved audio memory **#{saved.id}: {saved.title}** "
                            f"under **{saved.category}**."
                        )
                except Exception as exc:
                    st.error(str(exc))


def _render_image_memory_tab() -> None:
    """Render the Image / OCR upload and extraction tab."""
    with st.container(border=True):
        st.caption(
            f"Supported formats: PNG, JPG, JPEG (max {MAX_UPLOAD_SIZE_MB} MB). "
            "OCR runs locally with Tesseract. RecallMe AI never identifies people in photos."
        )
        uploaded = st.file_uploader(
            "Upload an image containing useful text",
            type=["png", "jpg", "jpeg"],
            key="image_uploader",
        )
        if uploaded is None:
            return

        file_bytes = uploaded.getvalue()
        file_sig = f"{uploaded.name}:{len(file_bytes)}"
        size_kb = len(file_bytes) / 1024.0
        st.caption(f"Selected file: **{uploaded.name}** ({size_kb:.1f} KB)")

        if st.session_state.get("image_sig") != file_sig:
            _clear_upload_draft("image")
            st.session_state.image_sig = file_sig

        st.image(file_bytes, caption=uploaded.name, width="stretch")

        if st.button(
            "Extract Text (OCR)",
            icon=":material/document_scanner:",
            type="primary",
        ):
            try:
                with st.spinner("Running Tesseract OCR locally..."):
                    result = extract_text_from_image_bytes(uploaded.name, file_bytes)
                _populate_upload_draft("image", result, text_key="extracted_text")
                if result["has_text"]:
                    st.success("Text extracted. Review and edit below before saving.")
                else:
                    st.warning(
                        "No readable text was detected in this image. "
                        "Enter notes manually below before saving."
                    )
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get("image_ready"):
            st.divider()
            title, extracted_text, category, person, tags, summary = _render_reviewed_upload_fields(
                prefix="image",
                text_label="Extracted Text Preview (editable) *",
                person_help="Enter people manually; RecallMe AI does not identify faces in photos.",
            )
            already_saved = st.session_state.get("image_saved_sig") == file_sig
            if already_saved:
                st.info("This image has already been saved. Upload a new file to add another.")
            elif st.button(
                "Save Image Memory",
                icon=":material/save:",
                type="primary",
            ):
                try:
                    with st.spinner("Checking for duplicates and saving image memory..."):
                        saved = queue_or_save_memory(
                            {
                                "source_type": "image",
                                "filename": uploaded.name,
                                "file_bytes": file_bytes,
                                "title": title,
                                "content": extracted_text,
                                "extracted_text": extracted_text,
                                "category": category,
                                "person": person,
                                "tags": tags,
                                "summary": summary,
                            },
                            origin="add_memory",
                        )
                    if saved is not None:
                        st.session_state.image_saved_sig = file_sig
                        st.session_state.image_ready = False
                        st.success(
                            f"Saved image memory **#{saved.id}: {saved.title}** "
                            f"under **{saved.category}**."
                        )
                except Exception as exc:
                    st.error(str(exc))


def _render_pdf_memory_tab() -> None:
    """Render the PDF Document upload and PyPDF extraction tab."""
    with st.container(border=True):
        st.caption(
            f"Supported format: PDF (max {MAX_UPLOAD_SIZE_MB} MB). "
            "Text extraction and chunked indexing run locally on your machine."
        )
        uploaded = st.file_uploader(
            "Upload a PDF document",
            type=["pdf"],
            key="pdf_uploader",
        )
        if uploaded is None:
            return

        file_bytes = uploaded.getvalue()
        file_sig = f"{uploaded.name}:{len(file_bytes)}"
        size_kb = len(file_bytes) / 1024.0
        st.caption(f"Selected file: **{uploaded.name}** ({size_kb:.1f} KB)")

        if st.session_state.get("pdf_sig") != file_sig:
            _clear_upload_draft("pdf")
            st.session_state.pdf_sig = file_sig

        if st.button(
            "Extract PDF Text",
            icon=":material/picture_as_pdf:",
            type="primary",
        ):
            try:
                with st.spinner("Extracting text from PDF pages..."):
                    result = extract_text_from_pdf_bytes(uploaded.name, file_bytes)
                _populate_upload_draft("pdf", result, text_key="extracted_text")
                st.session_state.pdf_pages = int(result["page_count"])
                st.session_state.pdf_warning = str(result.get("warning", ""))
                if result["is_scanned"]:
                    st.warning(st.session_state.pdf_warning)
                else:
                    st.success(
                        f"Extracted text from {result['pages_with_text']} of "
                        f"{result['page_count']} page(s). Review below before saving."
                    )
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get("pdf_ready"):
            st.divider()
            if st.session_state.get("pdf_warning"):
                st.warning(st.session_state.pdf_warning)
            title, extracted_text, category, person, tags, summary = _render_reviewed_upload_fields(
                prefix="pdf",
                text_label="Extracted PDF Text Preview (editable) *",
            )
            already_saved = st.session_state.get("pdf_saved_sig") == file_sig
            if already_saved:
                st.info("This PDF has already been saved. Upload a new file to add another.")
            elif st.button(
                "Save PDF Memory",
                icon=":material/save:",
                type="primary",
            ):
                try:
                    with st.spinner("Checking for duplicates and saving PDF memory..."):
                        saved = queue_or_save_memory(
                            {
                                "source_type": "pdf",
                                "filename": uploaded.name,
                                "file_bytes": file_bytes,
                                "title": title,
                                "content": extracted_text,
                                "extracted_text": extracted_text,
                                "page_count": int(st.session_state.get("pdf_pages", 1)),
                                "category": category,
                                "person": person,
                                "tags": tags,
                                "summary": summary,
                            },
                            origin="add_memory",
                        )
                    if saved is not None:
                        st.session_state.pdf_saved_sig = file_sig
                        st.session_state.pdf_ready = False
                        st.success(
                            f"Saved PDF memory **#{saved.id}: {saved.title}** "
                            f"under **{saved.category}**."
                        )
                except Exception as exc:
                    st.error(str(exc))


def _render_add_memory() -> None:
    """Render the Add Memory page supporting Text, Audio, Image OCR, and PDF."""
    render_page_header(
        "CAPTURE",
        "Add Memory",
        "Save text notes, voice recordings, images (OCR), or PDF documents into your Second Brain.",
    )

    notice = st.session_state.pop("duplicate_resolution_notice", None)
    if notice:
        level, msg = notice
        if level == "success":
            st.success(msg)
        else:
            st.info(msg)

    render_duplicate_review_panel(
        on_clear_draft_fn=_clear_upload_draft,
        origin_filter="add_memory",
    )

    tab_text, tab_audio, tab_image, tab_pdf = st.tabs(
        ["Text Memory", "Voice / Audio", "Image / OCR", "PDF Document"]
    )
    with tab_text:
        _render_text_memory_tab()
    with tab_audio:
        _render_audio_memory_tab()
    with tab_image:
        _render_image_memory_tab()
    with tab_pdf:
        _render_pdf_memory_tab()


def _set_search_example(example_query: str) -> None:
    """Populate the semantic search box with a clicked example question."""
    st.session_state.semantic_search_query = example_query
    st.session_state.run_semantic_search = True


def _render_search_memories() -> None:
    """Render the Hybrid Search page combining ChromaDB semantic search and SQLite FTS5."""
    render_page_header(
        "HYBRID DISCOVERY",
        "Search Memories",
        "Search by meaning and exact keywords using Sentence Transformers, ChromaDB, and SQLite FTS5 (RRF).",
    )

    if "semantic_search_query" not in st.session_state:
        st.session_state.semantic_search_query = ""

    example_questions = [
        "Which Python course did my friend recommend?",
        "What did I discuss with my teacher last week?",
        "Which book did I want to purchase?",
        "Show all the SQL resources I saved.",
    ]

    with st.container(border=True):
        query_col, btn_col = st.columns([4.4, 1.1])
        with query_col:
            query = st.text_input(
                "Search in natural language",
                key="semantic_search_query",
                placeholder="e.g., What restaurant did my colleague recommend?",
                label_visibility="collapsed",
            )
        with btn_col:
            search_clicked = st.button(
                "Search",
                icon=":material/search:",
                type="primary",
                width="stretch",
            )

        st.markdown("**Quick queries**")
        ex_cols = st.columns(len(example_questions))
        for idx, question in enumerate(example_questions):
            with ex_cols[idx]:
                st.button(
                    question,
                    key=f"ex_q_{idx}",
                    width="stretch",
                    on_click=_set_search_example,
                    args=(question,),
                )

        with st.expander("Filters & search mode", expanded=False):
            f1, f2, f3, f4, f5 = st.columns([1.15, 1.15, 1.0, 0.95, 1.1])
            with f1:
                search_mode_label = st.selectbox(
                    "Mode",
                    options=("Hybrid (RRF)", "Semantic only", "Keyword only"),
                    key="search_mode_select",
                )
            with f2:
                selected_category = st.selectbox(
                    "Category Filter",
                    options=("All",) + DEFAULT_CATEGORIES,
                    key="search_cat_filter",
                )
            with f3:
                selected_source = st.selectbox(
                    "Source Type",
                    options=("All",) + SOURCE_TYPES,
                    key="search_src_filter",
                )
            with f4:
                top_k = st.slider("Max Results", min_value=1, max_value=20, value=5)
            with f5:
                min_score_pct = st.slider(
                    "Min Semantic (%)", min_value=0, max_value=80, value=15, step=5
                )

            use_date_filter = st.checkbox("Filter results by date range", value=False)
            start_date: date | None = None
            end_date: date | None = None
            if use_date_filter:
                d1, d2 = st.columns(2)
                with d1:
                    start_date = st.date_input(
                        "From", value=date.today() - timedelta(days=30), key="search_from"
                    )
                with d2:
                    end_date = st.date_input("To", value=date.today(), key="search_to")

    should_search = (
        search_clicked
        or st.session_state.pop("run_semantic_search", False)
        or bool(query.strip())
    )
    if not should_search:
        with st.container(border=True):
            render_empty_state(
                "search",
                "Search across everything you saved",
                "Enter a natural-language question above or choose one of the quick queries.",
            )
        return

    if not query.strip():
        st.warning("Please enter a search question or phrase.")
        return

    mode_map = {
        "Hybrid (RRF)": "hybrid",
        "Semantic only": "semantic",
        "Keyword only": "keyword",
    }
    try:
        with st.spinner("Searching memories..."):
            results = hybrid_search(
                query=query,
                top_k=top_k,
                category=selected_category,
                source_type=selected_source,
                min_semantic_score=min_score_pct / 100.0,
                start_date=start_date,
                end_date=end_date,
                mode=mode_map[search_mode_label],
            )
    except Exception as exc:
        st.error(f"Search failed: {exc}")
        return

    st.write(f"Found **{len(results)}** matching memory item(s).")
    if not results:
        st.info(
            "No matching memories met the current filters or relevance threshold. "
            "Try adjusting **Min Semantic (%)** or your query terms."
        )
        return

    for item in results:
        render_memory_card(
            item["memory"],
            key_prefix="search",
            similarity_score=item.get("semantic_score"),
            matched_snippet=item.get("matched_text"),
            retrieval_sources=item.get("retrieval_sources"),
            rrf_score=item.get("rrf_score"),
            rerank_score=item.get("rerank_score"),
            reranked=bool(item.get("reranked", False)),
        )


def _render_all_memories() -> None:
    """Render the Memory Library with search, source/category/tag/date filters, and sorting."""
    render_page_header(
        "LIBRARY",
        "All Memories",
        "Search, filter, sort, inspect, edit, or delete your saved memories.",
    )

    available_tags = list_all_tags()

    with st.container(border=True):
        search_query = st.text_input(
            "Search library",
            placeholder="Search titles, transcripts, OCR text, summaries, people, or tags...",
            label_visibility="collapsed",
        )

        f1, f2, f3, f4 = st.columns(4, gap="small")
        with f1:
            selected_category = st.selectbox(
                "Category",
                options=("All",) + DEFAULT_CATEGORIES,
            )
        with f2:
            selected_source = st.selectbox(
                "Source Type",
                options=("All",) + SOURCE_TYPES,
                key="all_source_filter",
            )
        with f3:
            selected_tag = st.selectbox(
                "Tag",
                options=["All"] + available_tags,
                key="all_tag_filter",
            )
        with f4:
            sort_label = st.selectbox(
                "Sort By",
                options=("Newest first", "Oldest first"),
                key="all_sort_order",
            )

        use_date_filter = st.checkbox("Filter by date range", value=False)

        start_date: date | None = None
        end_date: date | None = None
        if use_date_filter:
            d_col1, d_col2 = st.columns(2)
            with d_col1:
                start_date = st.date_input("From", value=date.today() - timedelta(days=30))
            with d_col2:
                end_date = st.date_input("To", value=date.today())

    sort_order = "oldest" if sort_label == "Oldest first" else "newest"
    memories = list_memories(
        category=selected_category,
        source_type=selected_source,
        search_query=search_query,
        start_date=start_date,
        end_date=end_date,
        tag=selected_tag,
        sort_order=sort_order,
    )

    st.caption(f"Showing {len(memories)} memory item(s)")

    if not memories:
        with st.container(border=True):
            render_empty_state(
                "layers",
                "No memories found",
                "No saved items match the active search or filters. Adjust your filters or add a new memory.",
            )
        return

    for mem in memories:
        render_memory_card(mem, key_prefix="all")


def _render_daily_summary() -> None:
    """Render the Daily Memory Summary page generated deterministically from SQLite."""
    render_page_header(
        "DAILY DIGEST",
        "Daily Summary",
        "Deterministic local summary of memories saved today or within a selected date range.",
    )

    with st.container(border=True):
        mode_col, date_col = st.columns([1.2, 2])
        with mode_col:
            range_mode = st.radio(
                "Summary Scope",
                options=["Today", "Single Date", "Date Range"],
                horizontal=True,
            )

        start_dt = date.today()
        end_dt = date.today()
        with date_col:
            if range_mode == "Single Date":
                start_dt = st.date_input("Select Date", value=date.today(), key="daily_single")
                end_dt = start_dt
            elif range_mode == "Date Range":
                d1, d2 = st.columns(2)
                with d1:
                    start_dt = st.date_input(
                        "Start Date", value=date.today() - timedelta(days=6), key="daily_start"
                    )
                with d2:
                    end_dt = st.date_input("End Date", value=date.today(), key="daily_end")

    summary_data = generate_daily_summary(start_date=start_dt, end_date=end_dt)

    if int(summary_data["total"]) == 0:  # type: ignore[arg-type]
        with st.container(border=True):
            render_empty_state(
                "calendar",
                "No memories recorded",
                str(summary_data["headline"]),
            )
        return

    st.success(str(summary_data["headline"]))

    by_source: dict[str, int] = summary_data["by_source"]  # type: ignore[assignment]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Saved", int(summary_data["total"]))  # type: ignore[arg-type]
    m2.metric("Text", by_source.get("text", 0))
    m3.metric("Audio", by_source.get("audio", 0))
    m4.metric("Image", by_source.get("image", 0))
    m5.metric("PDF", by_source.get("pdf", 0))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    cat_col, src_col = st.columns([1.4, 1], gap="large")
    grouped: dict[str, list[object]] = summary_data["grouped_by_category"]  # type: ignore[assignment]

    with cat_col:
        st.markdown("#### Grouped by Category")
        for category, items in sorted(grouped.items(), key=lambda pair: (-len(pair[1]), pair[0])):
            with st.expander(f"{category} ({len(items)})", expanded=True):
                for mem in items:
                    person_part = f" • {mem.person}" if mem.person else ""  # type: ignore[attr-defined]
                    tags_part = f" • {', '.join(f'#{t}' for t in mem.tags)}" if mem.tags else ""  # type: ignore[attr-defined]
                    st.markdown(
                        f"- **{mem.title}** (`{mem.source_type}`{person_part}{tags_part}) — "  # type: ignore[attr-defined]
                        f"{mem.summary or mem.extracted_text}"  # type: ignore[attr-defined]
                    )

    with src_col:
        st.markdown("#### Grouped by Source Type")
        all_items: list[object] = summary_data["memories"]  # type: ignore[assignment]
        for src in SOURCE_TYPES:
            src_items = [m for m in all_items if m.source_type == src]  # type: ignore[attr-defined]
            if src_items:
                with st.container(border=True):
                    st.markdown(f"**{src.upper()}** ({len(src_items)})")
                    for item in src_items:
                        st.caption(f"• {item.title} ({item.category})")  # type: ignore[attr-defined]


def _render_settings() -> None:
    """Render organized Settings sections without ever exposing API keys."""
    render_page_header(
        "SYSTEM",
        "Settings",
        "Gemini status, retrieval configuration, ChromaDB indexing, privacy, and app details.",
    )

    env_exists = ENV_FILE_PATH.exists()
    gemini_ready = is_gemini_configured()
    active_model = os.getenv("GEMINI_MODEL", "").strip() or GEMINI_MODEL

    if "rag_top_k" not in st.session_state:
        st.session_state.rag_top_k = 5
    if "rag_min_score" not in st.session_state:
        st.session_state.rag_min_score = 25

    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Gemini Configuration & Connection")
            st.write(f"- **Provider:** `{LLM_PROVIDER}`")
            st.write(f"- **Active Model:** `{active_model}`")
            st.write(
                f"- **`.env` File:** {'Detected' if env_exists else 'Not found (using defaults)'}"
            )
            st.write(
                f"- **API Key Status:** {'Configured (hidden)' if gemini_ready else 'Not configured'}"
            )
            if st.button(
                "Test API Connection",
                icon=":material/wifi_tethering:",
                width="stretch",
            ):
                with st.spinner("Checking live Gemini API connectivity..."):
                    ok, msg = check_gemini_connection()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

        with st.container(border=True):
            st.markdown("#### Privacy & Data Handling")
            st.info(
                "RecallMe AI is a local single-user application. SQLite records, uploaded files, "
                "Whisper transcription, Tesseract OCR, PyPDF extraction, and ChromaDB embeddings "
                "stay on your Mac. Only retrieved memory excerpts relevant to your question are sent "
                "to Google Gemini when you submit a query in **Ask RecallMe AI**."
            )

    with right_col:
        with st.container(border=True):
            st.markdown("#### Retrieval Configuration")
            st.slider(
                "Max retrieved memories per question",
                min_value=1,
                max_value=10,
                key="rag_top_k",
            )
            st.slider(
                "Minimum similarity threshold (%)",
                min_value=0,
                max_value=80,
                step=5,
                key="rag_min_score",
            )

        with st.container(border=True):
            st.markdown("#### Memory & Vector Indexing")
            try:
                vec_stats = get_vector_store_stats()
                sql_stats = get_memory_stats()
                st.write(f"- **Embedding Model:** `{vec_stats['embedding_model']}`")
                st.write(f"- **SQLite Database:** `{DATABASE_PATH}`")
                st.write(f"- **ChromaDB Path:** `{vec_stats['chroma_dir']}`")
                st.write(
                    f"- **Indexed Memories:** {vec_stats['indexed_memories']} / "
                    f"{sql_stats['total_memories']} ({vec_stats['chunk_count']} vector chunks)"
                )
                if st.button(
                    "Rebuild Vector Index from SQLite",
                    icon=":material/refresh:",
                    width="stretch",
                ):
                    with st.spinner("Re-indexing all memories into ChromaDB..."):
                        chunks = rebuild_vector_index(list_memories())
                    st.success(f"Rebuilt vector index successfully ({chunks} chunks indexed).")
                if st.button(
                    "Enrich Existing Memories (AI Summary, Tags & Entities)",
                    icon=":material/auto_awesome:",
                    width="stretch",
                ):
                    with st.spinner("Generating missing AI summaries, tags, and entities..."):
                        res = backfill_smart_metadata()
                    st.success(
                        f"Smart backfill complete: {res['updated']} updated, "
                        f"{res['skipped']} skipped, {res['errors']} failed."
                    )
            except Exception as exc:
                st.warning(f"Could not read vector index stats: {exc}")

        with st.container(border=True):
            st.markdown("#### Application Information")
            st.write(f"- **Product:** {APP_NAME}")
            st.write(f"- **Max Upload Size:** {MAX_UPLOAD_SIZE_MB} MB")
            st.write("- **Storage Mode:** Local single-user SQLite + ChromaDB")


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="RecallMe AI – Your Second Brain",
        page_icon=":material/psychology:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_global_styles()
    init_db()

    stats = get_memory_stats()
    selected_page = render_sidebar(
        total_memories=int(stats["total_memories"]),  # type: ignore[arg-type]
        saved_today=int(stats["saved_today"]),  # type: ignore[arg-type]
    )

    if selected_page == "Ask RecallMe AI":
        render_chat_interface()
    elif selected_page == "Dashboard":
        render_dashboard(stats)
    elif selected_page == "Add Memory":
        _render_add_memory()
    elif selected_page == "Search Memories":
        _render_search_memories()
    elif selected_page == "All Memories":
        _render_all_memories()
    elif selected_page == "Daily Summary":
        _render_daily_summary()
    elif selected_page == "Memory Timeline":
        render_memory_timeline_page()
    elif selected_page == "Knowledge Graph":
        render_knowledge_graph_page()
    elif selected_page == "Related Memories":
        render_related_memories_page()
    elif selected_page == "Settings":
        _render_settings()

    pending_dialog_id = st.session_state.pop("open_memory_dialog_id", None)
    if pending_dialog_id is not None:
        linked_memory = get_memory_by_id(int(pending_dialog_id))
        if linked_memory is not None:
            show_memory_details_dialog(linked_memory)


if __name__ == "__main__":
    main()
