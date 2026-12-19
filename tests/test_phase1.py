"""Automated tests for RecallMe AI Phase 1 (SQLite, Memory Service, Helpers, UI)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sqlite3
import pytest

from database.db import get_connection, init_db
from services.memory_service import (
    create_memory,
    delete_memory,
    get_memory_by_id,
    get_memory_stats,
    list_memories,
    update_memory,
)
from utils.helpers import generate_fallback_summary, parse_tags, suggest_category


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    """Create and initialize a temporary SQLite database for isolated tests."""
    db_file = tmp_path / "test_recallme.db"
    init_db(db_file)
    return db_file


def test_schema_creates_all_required_tables(temp_db: Path) -> None:
    """Verify all four required tables exist after init_db()."""
    with get_connection(temp_db) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    table_names = {row["name"] for row in rows}
    assert {"memories", "tags", "memory_tags", "chat_history"}.issubset(table_names)


def test_foreign_key_constraint_enforced(temp_db: Path) -> None:
    """Ensure memory_tags rejects nonexistent memory_id values."""
    with get_connection(temp_db) as conn:
        conn.execute("INSERT INTO tags (tag_name) VALUES ('python')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO memory_tags (memory_id, tag_id) VALUES (9999, 1)"
            )


def test_create_read_update_delete_memory(temp_db: Path) -> None:
    """Test full text memory CRUD lifecycle and tag normalization."""
    created = create_memory(
        title="Python course from friend",
        original_content="Rohan recommended the 100 Days of Code Python course on Udemy.",
        category="Education",
        person="Rohan",
        tags="Python, course, python, Learning",
        db_path=temp_db,
    )

    assert created.id > 0
    assert created.source_type == "text"
    assert created.tags == ["course", "learning", "python"]
    assert "100 Days of Code" in created.summary

    fetched = get_memory_by_id(created.id, db_path=temp_db)
    assert fetched is not None
    assert fetched.person == "Rohan"

    updated = update_memory(
        memory_id=created.id,
        title="Updated Python course",
        original_content="Rohan recommended Angela Yu's Python course on Udemy.",
        category="Friends",
        person="Rohan",
        tags="udemy, python",
        summary="Rohan suggested Angela Yu's Python course.",
        db_path=temp_db,
    )
    assert updated is not None
    assert updated.title == "Updated Python course"
    assert updated.category == "Friends"
    assert updated.tags == ["python", "udemy"]

    # Confirm orphaned tags ('course', 'learning') were cleaned up
    with get_connection(temp_db) as conn:
        tag_names = {
            row["tag_name"]
            for row in conn.execute("SELECT tag_name FROM tags").fetchall()
        }
    assert tag_names == {"python", "udemy"}

    deleted = delete_memory(created.id, db_path=temp_db)
    assert deleted is True
    assert get_memory_by_id(created.id, db_path=temp_db) is None


def test_validation_rejects_empty_title_or_content(temp_db: Path) -> None:
    """Empty title or content should raise ValueError cleanly."""
    with pytest.raises(ValueError, match="Title"):
        create_memory(title="   ", original_content="Some content", db_path=temp_db)

    with pytest.raises(ValueError, match="content"):
        create_memory(title="Valid Title", original_content="   ", db_path=temp_db)


def test_list_memories_filters_and_stats(temp_db: Path) -> None:
    """Test keyword, category, and date filtering plus dashboard stats."""
    create_memory(
        title="Buy standing desk",
        original_content="Check FlexiSpot standing desk price next week.",
        category="Shopping",
        tags="desk, office",
        db_path=temp_db,
    )
    create_memory(
        title="SQL Practice Resource",
        original_content="Teacher suggested Mode Analytics SQL tutorial.",
        category="Education",
        person="Prof. Rao",
        tags="sql, tutorial",
        db_path=temp_db,
    )

    sql_results = list_memories(search_query="sql", db_path=temp_db)
    assert len(sql_results) == 1
    assert sql_results[0].title == "SQL Practice Resource"

    shopping_results = list_memories(category="Shopping", db_path=temp_db)
    assert len(shopping_results) == 1
    assert shopping_results[0].title == "Buy standing desk"

    today_results = list_memories(
        start_date=date.today(), end_date=date.today(), db_path=temp_db
    )
    assert len(today_results) == 2

    stats = get_memory_stats(db_path=temp_db)
    assert stats["total_memories"] == 2
    assert stats["saved_today"] == 2
    assert stats["by_source"]["text"] == 2
    assert stats["by_category"] == {"Education": 1, "Shopping": 1}


def test_helpers() -> None:
    """Test tag parsing, fallback summary, and category suggestion."""
    assert parse_tags(" Python, sql, PYTHON , ") == ["python", "sql"]
    assert suggest_category("Buy milk and groceries at store") == "Shopping"
    summary = generate_fallback_summary(
        "First sentence explains the core topic clearly for testing. "
        "Second sentence adds extra detail that pushes total length higher."
    )
    assert summary.startswith("First sentence explains")


def test_streamlit_app_renders_and_saves_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run Streamlit's AppTest against app.py using an isolated temporary database."""
    from streamlit.testing.v1 import AppTest
    import database.db as db_module
    import services.embedding_service as emb_module
    import app as app_module

    test_db_path = tmp_path / "ui_test.db"
    test_chroma_path = tmp_path / "ui_test_chroma"
    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db_path)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db_path)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma_path)

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=10,
    )
    at.run()
    assert not at.exception

    # Navigate to Add Memory page via sidebar radio
    at.sidebar.radio[0].set_value("Add Memory").run()
    assert not at.exception

    # Fill title and content and click Save Memory
    at.text_input[0].set_value("Recommended Python Course")
    at.text_area[0].set_value("My friend recommended Automate the Boring Stuff.")
    save_btn = [b for b in at.button if "Save Memory" in b.label][0]
    save_btn.click().run()

    assert not at.exception
    assert any("Saved memory" in s.value for s in at.success)

    # Verify it persisted in the isolated DB and appears on All Memories
    at.sidebar.radio[0].set_value("All Memories").run()
    assert not at.exception
    saved_items = list_memories(db_path=test_db_path)
    assert len(saved_items) == 1
    assert saved_items[0].title == "Recommended Python Course"

    # Verify Dashboard renders chart and metrics with saved data
    at.sidebar.radio[0].set_value("Dashboard").run()
    assert not at.exception

    # Verify Settings page renders cleanly
    at.sidebar.radio[0].set_value("Settings").run()
    assert not at.exception
