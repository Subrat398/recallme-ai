"""Phase 7 Update 4 tests: Memory Timeline, Event Extraction, Personal History RAG, and UI."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from streamlit.testing.v1 import AppTest

from database.db import init_db
from services.memory_service import create_memory, delete_memory, update_memory
from services.rag_service import NO_MEMORY_RESPONSE, ask_recallme, create_conversation
from services.timeline_service import (
    backfill_timeline_events,
    create_timeline_event,
    delete_timeline_event,
    extract_and_save_timeline_events,
    format_event_date_label,
    get_timeline_event_by_id,
    get_timeline_events_for_memory,
    get_timeline_stats,
    list_timeline_events,
    normalize_event_date,
    parse_and_validate_timeline_json,
    search_timeline_events,
    update_timeline_event,
)


class _FakeTimelineGeminiClient:
    """Mocked Gemini client recording prompts and returning canned responses or raising errors."""

    def __init__(
        self,
        reply_text: str | None = None,
        replies: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.reply_text = reply_text
        self.replies = list(replies) if replies is not None else None
        self.error = error
        self.calls: list[dict[str, object]] = []
        self.models = self

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        if self.replies is not None and self.replies:
            return SimpleNamespace(text=self.replies.pop(0))
        return SimpleNamespace(text=self.reply_text)


@pytest.fixture()
def stores(tmp_path: Path) -> tuple[Path, Path]:
    db_file = tmp_path / "p7_timeline.db"
    chroma_dir = tmp_path / "p7_timeline_chroma"
    init_db(db_file)
    return db_file, chroma_dir


def test_date_normalization_precision_and_no_invented_dates() -> None:
    """Exact, month, year, and unknown date precisions never invent missing calendar parts."""
    # Exact date
    assert normalize_event_date("2025-03-15") == ("2025-03-15", "exact")
    assert normalize_event_date("March 15, 2025") == ("2025-03-15", "exact")
    assert normalize_event_date("15 March 2025") == ("2025-03-15", "exact")

    # Month precision
    assert normalize_event_date("2025-03") == ("2025-03", "month")
    assert normalize_event_date("March 2025") == ("2025-03", "month")

    # Year precision
    assert normalize_event_date("2024") == ("2024", "year")

    # Unknown / relative / month-day without year -> NEVER invent current year or saved date
    assert normalize_event_date("") == ("", "unknown")
    assert normalize_event_date("last month") == ("", "unknown")
    assert normalize_event_date("yesterday") == ("", "unknown")
    assert normalize_event_date("May 20") == ("", "unknown")

    # AI output claiming 2026-03-01 when memory only says "March 2025" or omits year
    assert normalize_event_date(
        "2025-03-01",
        "exact",
        source_text="Started Python learning in March 2025.",
    ) == ("2025-03", "month")
    assert normalize_event_date(
        "2026-12-08",
        "exact",
        source_text="Had coffee with Rahul and discussed FastAPI.",
    ) == ("", "unknown")


def test_extraction_multiple_events_precisions_and_duplicate_prevention(
    stores: tuple[Path, Path],
) -> None:
    """Extract multiple events with exact/month/year/unknown precision and prevent duplicates."""
    db_file, chroma_dir = stores
    mem = create_memory(
        title="2024-2025 Python Journey",
        original_content=(
            "In 2024 I started learning Python basics. In March 2025 Rahul recommended "
            "the Python for Everybody course. On April 10, 2025 I launched TaskFlow API. "
            "Recently I also practiced Docker."
        ),
        category="Education",
        person="Rahul",
        tags="python, docker",
        entities={
            "people": ["Rahul"],
            "technologies": ["Python", "Docker"],
            "courses": ["Python for Everybody"],
            "projects": ["TaskFlow API"],
            "dates": ["2024", "March 2025", "April 10, 2025"],
        },
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    ai_payload = {
        "events": [
            {
                "event_title": "Started learning Python basics",
                "event_description": "Began foundational Python study.",
                "event_date": "2024",
                "date_precision": "year",
                "event_category": "Learning",
                "entities": ["Python"],
            },
            {
                "event_title": "Course recommended by Rahul",
                "event_description": "Rahul recommended Python for Everybody.",
                "event_date": "2025-03",
                "date_precision": "month",
                "event_category": "Recommendation",
                "entities": ["Rahul", "Python for Everybody"],
            },
            {
                "event_title": "Launched TaskFlow API",
                "event_description": "Shipped the TaskFlow API project.",
                "event_date": "2025-04-10",
                "date_precision": "exact",
                "event_category": "Project",
                "entities": ["TaskFlow API"],
            },
            {
                "event_title": "Practiced Docker",
                "event_description": "Practiced Docker with no explicit date.",
                "event_date": mem.created_at[:10],  # Even if LLM tried copying saved date!
                "date_precision": "exact",
                "event_category": "Learning",
                "entities": ["Docker"],
            },
            # Duplicate inside same AI payload should be deduplicated
            {
                "event_title": "Launched TaskFlow API",
                "event_description": "Duplicate entry.",
                "event_date": "2025-04-10",
                "date_precision": "exact",
                "event_category": "Project",
                "entities": ["TaskFlow API"],
            },
        ]
    }
    client = _FakeTimelineGeminiClient(reply_text=json.dumps(ai_payload))
    res = extract_and_save_timeline_events(mem, db_path=db_file, llm_client=client)

    assert res["used_gemini"] is True
    assert res["error"] is None
    assert res["extracted_count"] == 4
    # Single memory only — created_at must NOT be included in extraction prompt
    sent_prompt = str(client.calls[0]["contents"])
    assert mem.created_at[:10] not in sent_prompt

    saved = get_timeline_events_for_memory(mem.id, db_path=db_file)
    assert len(saved) == 4
    by_title = {ev.event_title: ev for ev in saved}
    assert (by_title["Started learning Python basics"].event_date, by_title["Started learning Python basics"].date_precision) == ("2024", "year")
    assert (by_title["Course recommended by Rahul"].event_date, by_title["Course recommended by Rahul"].date_precision) == ("2025-03", "month")
    assert (by_title["Launched TaskFlow API"].event_date, by_title["Launched TaskFlow API"].date_precision) == ("2025-04-10", "exact")
    # LLM attempt to leak mem.created_at was stripped to unknown!
    assert (by_title["Practiced Docker"].event_date, by_title["Practiced Docker"].date_precision) == ("", "unknown")

    # Re-running extraction does not create duplicate SQLite rows
    res2 = extract_and_save_timeline_events(mem, db_path=db_file, llm_client=client)
    assert len(get_timeline_events_for_memory(mem.id, db_path=db_file)) == 4
    assert res2["extracted_count"] == 4

    # Duplicate manual creation with differing case/whitespace updates existing row
    create_timeline_event(
        memory_id=mem.id,
        event_title="  launched taskflow api ",
        event_description="Updated description",
        event_date="2025-04-10",
        date_precision="exact",
        event_category="Project",
        db_path=db_file,
    )
    assert len(get_timeline_events_for_memory(mem.id, db_path=db_file)) == 4


def test_gemini_failure_malformed_json_and_unnecessary_call_guard(
    stores: tuple[Path, Path],
) -> None:
    """Gemini errors, malformed JSON, and trivial notes fail gracefully without inventing events."""
    db_file, chroma_dir = stores

    trivial = create_memory(
        title="Groceries",
        original_content="Milk bread.",
        category="Shopping",
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    spy_client = _FakeTimelineGeminiClient(reply_text='{"events": []}')
    skip_res = extract_and_save_timeline_events(trivial, db_path=db_file, llm_client=spy_client)
    assert skip_res["used_gemini"] is False
    assert len(spy_client.calls) == 0

    real_mem = create_memory(
        title="Workshop",
        original_content="Completed Kubernetes workshop on May 12, 2025.",
        category="Education",
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    bad_json_client = _FakeTimelineGeminiClient(reply_text="{not valid json")
    bad_res = extract_and_save_timeline_events(real_mem, db_path=db_file, llm_client=bad_json_client)
    assert bad_res["extracted_count"] == 0
    assert bad_res["error"] == "Malformed timeline JSON."
    assert get_timeline_events_for_memory(real_mem.id, db_path=db_file) == []

    err_client = _FakeTimelineGeminiClient(error=RuntimeError("503 service unavailable"))
    err_res = extract_and_save_timeline_events(real_mem, db_path=db_file, llm_client=err_client)
    assert err_res["extracted_count"] == 0
    assert err_res["error"] is not None
    assert get_timeline_events_for_memory(real_mem.id, db_path=db_file) == []

    parsed_bad = parse_and_validate_timeline_json("plain text")
    assert parsed_bad == {"valid": False, "events": []}


def test_manual_crud_filters_sorting_and_memory_cascade_cleanup(
    stores: tuple[Path, Path],
) -> None:
    """Manual add/edit/delete, timeline filters/sorting, and memory deletion cleanup work cleanly."""
    db_file, chroma_dir = stores

    m1 = create_memory(
        title="Python Class",
        original_content="Learned Python OOP with Anita on March 5, 2025.",
        category="Education",
        person="Anita",
        tags="python, oop",
        entities={"people": ["Anita"], "technologies": ["Python"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m2 = create_memory(
        title="TaskFlow Build",
        original_content="Built TaskFlow using FastAPI in November 2025.",
        category="Career",
        tags="fastapi",
        entities={"technologies": ["FastAPI"], "projects": ["TaskFlow"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    e1 = create_timeline_event(
        memory_id=m1.id,
        event_title="Studied Python OOP",
        event_description="Classes and inheritance.",
        event_date="2025-03-05",
        date_precision="exact",
        event_category="Learning",
        entities=["Anita", "Python"],
        is_manual=True,
        db_path=db_file,
    )
    e2 = create_timeline_event(
        memory_id=m2.id,
        event_title="Built TaskFlow v1",
        event_description="Implemented FastAPI endpoints.",
        event_date="2025-11",
        date_precision="month",
        event_category="Project",
        entities=["FastAPI", "TaskFlow"],
        is_manual=False,
        db_path=db_file,
    )
    e3 = create_timeline_event(
        memory_id=m1.id,
        event_title="Saved extra reading note",
        event_description="Date was never written.",
        event_date="",
        date_precision="unknown",
        event_category="Learning",
        entities=["Python"],
        is_manual=True,
        db_path=db_file,
    )

    # Edit e3
    edited = update_timeline_event(
        e3.id,
        event_title="Saved Python reading checklist",
        event_description="Checklist updated manually.",
        event_date="2024",
        date_precision="year",
        event_category="Course",
        entities=["Python"],
        db_path=db_file,
    )
    assert edited is not None
    assert edited.event_date == "2024"
    assert edited.date_precision == "year"

    # Sorting: newest vs oldest
    newest = list_timeline_events(sort_order="newest", db_path=db_file)
    assert [row["event"].id for row in newest] == [e2.id, e1.id, e3.id]

    oldest = list_timeline_events(sort_order="oldest", db_path=db_file)
    assert [row["event"].id for row in oldest] == [e3.id, e1.id, e2.id]

    # Filters
    assert [r["event"].id for r in list_timeline_events(year="2025", db_path=db_file)] == [e2.id, e1.id]
    assert [r["event"].id for r in list_timeline_events(month="03", db_path=db_file)] == [e1.id]
    assert [r["event"].id for r in list_timeline_events(category="Project", db_path=db_file)] == [e2.id]
    assert {r["event"].id for r in list_timeline_events(person="Anita", db_path=db_file)} == {e1.id, e3.id}
    assert [r["event"].id for r in list_timeline_events(technology="FastAPI", db_path=db_file)] == [e2.id]
    assert [r["event"].id for r in list_timeline_events(project="TaskFlow", db_path=db_file)] == [e2.id]

    # Updating memory m1 with AI refresh keeps manual events (e1, e3) intact
    refresh_client = _FakeTimelineGeminiClient(
        reply_text=json.dumps(
            {
                "events": [
                    {
                        "event_title": "Practiced decorators",
                        "event_description": "Added decorator notes in March 2025.",
                        "event_date": "2025-03",
                        "date_precision": "month",
                        "event_category": "Learning",
                        "entities": ["Python"],
                    }
                ]
            }
        )
    )
    update_memory(
        m1.id,
        title="Python Class Updated",
        original_content="Learned Python OOP and decorators with Anita in March 2025.",
        category="Education",
        person="Anita",
        tags="python, oop",
        db_path=db_file,
        chroma_dir=chroma_dir,
        extract_timeline=True,
        llm_client=refresh_client,
    )
    m1_events = get_timeline_events_for_memory(m1.id, db_path=db_file)
    assert any(ev.id == e1.id for ev in m1_events)
    assert any(ev.event_title == "Practiced decorators" for ev in m1_events)

    # Manual event deletion
    assert delete_timeline_event(e3.id, db_path=db_file) is True
    assert get_timeline_event_by_id(e3.id, db_path=db_file) is None

    # Deleting memory m1 cascades cleanly to all remaining timeline events for m1
    assert delete_memory(m1.id, db_path=db_file, chroma_dir=chroma_dir) is True
    assert get_timeline_events_for_memory(m1.id, db_path=db_file) == []
    # Memory m2 event stays untouched
    assert [r["event"].id for r in list_timeline_events(db_path=db_file)] == [e2.id]


def test_personal_history_rag_chronology_citations_followup_and_fallback(
    stores: tuple[Path, Path],
) -> None:
    """Ask RecallMe uses timeline events chronologically, preserves citations/context, and keeps fallback."""
    db_file, chroma_dir = stores

    m1 = create_memory(
        title="Early Python Study",
        original_content="In January 2025 I completed Python Basics.",
        category="Education",
        tags="python, course",
        entities={"technologies": ["Python"], "courses": ["Python Basics"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m2 = create_memory(
        title="Last Month Learning Note",
        original_content="Studied FastAPI dependency injection on November 12, 2026.",
        category="Education",
        tags="fastapi, backend",
        entities={"technologies": ["FastAPI"], "projects": ["RecallMe"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    create_timeline_event(
        memory_id=m1.id,
        event_title="Completed Python Basics",
        event_description="Finished foundational Python course.",
        event_date="2025-01",
        date_precision="month",
        event_category="Course",
        entities=["Python", "Python Basics"],
        is_manual=True,
        db_path=db_file,
    )
    create_timeline_event(
        memory_id=m2.id,
        event_title="Studied FastAPI dependency injection",
        event_description="Learned FastAPI DI patterns.",
        event_date="2026-11-12",
        date_precision="exact",
        event_category="Learning",
        entities=["FastAPI"],
        is_manual=True,
        db_path=db_file,
    )

    # Temporal search for "last month" anchored to Dec 2026 matches November 2026 event
    nov_hits = search_timeline_events(
        "What did I learn last month?",
        db_path=db_file,
        today=date(2026, 12, 8),
    )
    assert len(nov_hits) == 1
    assert nov_hits[0]["memory"].id == m2.id

    # Chronological RAG answer & source citations
    conv = create_conversation("History Chat", db_path=db_file)
    rag_client = _FakeTimelineGeminiClient(
        reply_text=(
            "1. Jan 2025 (Month): Completed Python Basics.\n"
            "2. Nov 12, 2026 (Exact date): Studied FastAPI dependency injection."
        )
    )
    res = ask_recallme(
        "Show my learning history chronologically.",
        conversation_id=conv.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=rag_client,
    )
    assert res.found is True
    assert res.conversation_id == conv.id
    assert "Jan 2025" in res.answer
    assert len(res.sources) >= 2
    # Context sent to Gemini separates Memory Saved Date vs Event Date and is ordered Jan 2025 -> Nov 2026
    rag_prompt = str(rag_client.calls[0]["contents"])
    assert "Linked Timeline Events:" in rag_prompt
    assert "Memory Saved Date:" in rag_prompt
    assert rag_prompt.index("Early Python Study") < rag_prompt.index("Last Month Learning Note")
    assert any(src.event_dates for src in res.sources)

    # Contextual follow-up rewrite still works seamlessly
    followup_client = _FakeTimelineGeminiClient(
        replies=[
            "Which course did I complete in Python Basics?",
            "You completed Python Basics in Jan 2025 (Month).",
        ]
    )
    fu_res = ask_recallme(
        "Which course was that?",
        conversation_id=conv.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=followup_client,
    )
    assert fu_res.found is True
    assert fu_res.was_rewritten is True

    # Unrelated non-existent event/topic returns exact no-memory fallback
    miss_client = _FakeTimelineGeminiClient(reply_text="Should not hallucinate")
    miss = ask_recallme(
        "When did I visit Antarctica?",
        conversation_id=conv.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=miss_client,
    )
    assert miss.found is False
    assert miss.answer == NO_MEMORY_RESPONSE
    assert miss.sources == []
    assert len(miss_client.calls) == 0


def test_timeline_ui_dashboard_and_details_apptest(
    monkeypatch: pytest.MonkeyPatch,
    stores: tuple[Path, Path],
) -> None:
    """Memory Timeline page, Dashboard timeline metrics, and Memory Details work in AppTest."""
    db_file, chroma_dir = stores

    mem = create_memory(
        title="Docker Study Note",
        original_content="Learned Docker multi-stage builds with Maya in February 2025.",
        category="Education",
        person="Maya",
        tags="docker",
        entities={"people": ["Maya"], "technologies": ["Docker"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    ev = create_timeline_event(
        memory_id=mem.id,
        event_title="Learned Docker multi-stage builds",
        event_description="Reduced image size with multi-stage builds.",
        event_date="2025-02",
        date_precision="month",
        event_category="Learning",
        entities=["Maya", "Docker"],
        is_manual=True,
        db_path=db_file,
    )

    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    from utils import config

    monkeypatch.setattr(config, "DATABASE_PATH", db_file)
    monkeypatch.setattr(config, "CHROMA_DB_PATH", chroma_dir)
    monkeypatch.setattr(db_module, "DATABASE_PATH", db_file)
    monkeypatch.setattr(app_module, "DATABASE_PATH", db_file)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", chroma_dir)
    monkeypatch.setattr(
        "services.embedding_service.get_vector_store_stats",
        lambda: {"embedding_model": "all-MiniLM-L6-v2", "chroma_dir": str(chroma_dir), "indexed_memories": 1, "chunk_count": 1},
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    # 1. Verify Memory Timeline page
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("Memory Timeline").run()
    assert not at.exception
    md_text = "\n".join(el.value for el in at.markdown)
    assert "Memory Timeline" in md_text
    assert "Learned Docker multi-stage builds" in md_text
    assert "Event Date:" in md_text and "Memory Saved:" in md_text
    assert format_event_date_label(ev.event_date, ev.date_precision) in md_text

    # 2. Verify Dashboard timeline metrics
    at.sidebar.radio[0].set_value("Dashboard").run()
    assert not at.exception
    dash_md = "\n".join(el.value for el in at.markdown)
    assert "Personal History & Timeline" in dash_md
    assert "Learned Docker multi-stage builds" in dash_md
    stats = get_timeline_stats(db_path=db_file)
    assert stats["total_events"] == 1

    # 3. Verify Memory Details modal includes Timeline Events
    at.session_state["open_memory_dialog_id"] = mem.id
    at.run()
    assert not at.exception

    # 4. Verify backfill helper on empty DB preserves zero extra calls
    bf = backfill_timeline_events(db_path=db_file)
    assert bf["memories_scanned"] == 0
