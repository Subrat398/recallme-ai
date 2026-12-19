"""Automated tests for RecallMe AI Phase 2 (Embeddings, ChromaDB, Semantic Search)."""

from __future__ import annotations

from pathlib import Path
import pytest

from database.db import init_db
from services.embedding_service import (
    chunk_text,
    get_indexed_memory_ids,
    get_vector_store_stats,
    rebuild_vector_index,
)
from services.memory_service import (
    create_memory,
    delete_memory,
    search_memories_semantic,
    update_memory,
)


@pytest.fixture()
def isolated_stores(tmp_path: Path) -> tuple[Path, Path]:
    """Create isolated SQLite DB and ChromaDB directories for Phase 2 testing."""
    db_file = tmp_path / "phase2_test.db"
    chroma_dir = tmp_path / "phase2_chroma"
    init_db(db_file)
    return db_file, chroma_dir


def test_chunk_text_splits_long_notes_with_overlap() -> None:
    """Long text should split into overlapping word-boundary chunks."""
    long_text = " ".join(f"word{i}" for i in range(180))
    chunks = chunk_text(long_text, chunk_size=250, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 250 for c in chunks)


def test_vector_sync_on_create_update_delete(isolated_stores: tuple[Path, Path]) -> None:
    """Creating, updating, and deleting memories should keep ChromaDB synchronized."""
    db_file, chroma_dir = isolated_stores

    mem = create_memory(
        title="Python Course Recommendation",
        original_content="My friend Rohan recommended the 100 Days of Code Python bootcamp.",
        category="Education",
        person="Rohan",
        tags="python, course",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    indexed = get_indexed_memory_ids(chroma_dir=chroma_dir)
    assert mem.id in indexed

    # Semantic search should retrieve it using natural language
    hits = search_memories_semantic(
        query="Which Python course did my friend recommend?",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(hits) == 1
    assert hits[0]["memory"].id == mem.id
    assert hits[0]["score"] > 0.3

    # Update the memory content and confirm vector search reflects updated meaning
    update_memory(
        memory_id=mem.id,
        title="Recommended Italian Restaurant",
        original_content="My colleague Priya suggested visiting Trattoria Bella for pasta.",
        category="Friends",
        person="Priya",
        tags="restaurant, food",
        summary="Priya recommended Trattoria Bella Italian restaurant.",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    restaurant_hits = search_memories_semantic(
        query="What restaurant did my colleague recommend?",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(restaurant_hits) == 1
    assert restaurant_hits[0]["memory"].title == "Recommended Italian Restaurant"

    # Delete and verify vectors are removed
    assert delete_memory(mem.id, db_path=db_file, chroma_dir=chroma_dir) is True
    assert mem.id not in get_indexed_memory_ids(chroma_dir=chroma_dir)


def test_semantic_search_ranking_and_category_filter(
    isolated_stores: tuple[Path, Path],
) -> None:
    """Natural-language queries should rank the right memory highest and obey filters."""
    db_file, chroma_dir = isolated_stores

    create_memory(
        title="SQL Learning Resources",
        original_content="Saved Mode Analytics SQL tutorial and LeetCode SQL 50 practice set.",
        category="Education",
        tags="sql, database",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    create_memory(
        title="Book to Purchase",
        original_content="Want to buy Designing Data-Intensive Applications by Martin Kleppmann.",
        category="Shopping",
        tags="book, reading",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    create_memory(
        title="Project Deadline Note",
        original_content="Submit the machine learning capstone report before Friday 5 PM.",
        category="Daily Tasks",
        tags="deadline, project",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    book_hits = search_memories_semantic(
        query="Which book did I want to purchase?",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert book_hits[0]["memory"].title == "Book to Purchase"

    edu_only_hits = search_memories_semantic(
        query="database practice resources",
        category="Education",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(edu_only_hits) == 1
    assert edu_only_hits[0]["memory"].title == "SQL Learning Resources"


def test_sync_unindexed_phase1_memories_and_rebuild(
    isolated_stores: tuple[Path, Path],
) -> None:
    """Memories saved with sync_vector=False should auto-index when semantic search runs."""
    db_file, chroma_dir = isolated_stores

    mem = create_memory(
        title="Teacher Discussion Notes",
        original_content="Discussed neural networks and backpropagation with Prof. Mehta.",
        category="Education",
        person="Prof. Mehta",
        db_path=db_file,
        chroma_dir=chroma_dir,
        sync_vector=False,
    )
    assert mem.id not in get_indexed_memory_ids(chroma_dir=chroma_dir)

    hits = search_memories_semantic(
        query="What did I discuss with my teacher?",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(hits) == 1
    assert hits[0]["memory"].id == mem.id

    chunks = rebuild_vector_index([mem], chroma_dir=chroma_dir)
    assert chunks >= 1
    stats = get_vector_store_stats(chroma_dir=chroma_dir)
    assert stats["indexed_memories"] == 1


def test_search_memories_page_in_streamlit_apptest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Search Memories UI page renders and executes semantic search cleanly."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module

    test_db = tmp_path / "ui_p2.db"
    test_chroma = tmp_path / "ui_p2_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)

    create_memory(
        title="Friend Python Course",
        original_content="Arjun recommended CS50P Python course from Harvard.",
        category="Education",
        person="Arjun",
        tags="python, cs50",
    )

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Search Memories").run()
    assert not at.exception

    # Click the first example question button
    ex_btn = [b for b in at.button if "Python course" in b.label][0]
    ex_btn.click().run()
    assert not at.exception
    assert any("Friend Python Course" in md.value for md in at.markdown)
