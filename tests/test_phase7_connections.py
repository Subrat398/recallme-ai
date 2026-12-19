"""Phase 7 Update 3 tests: Intelligent Memory Connections, Discovery, and Related UI."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import pytest

from database.db import get_connection, init_db
from services.connection_service import (
    clear_relationships_for_memory,
    create_or_update_relationship,
    delete_relationship,
    discover_all_missing_relationships,
    discover_relationships_for_memory,
    get_related_memories,
    list_all_relationships,
    normalize_relationship_type,
    validate_confidence_score,
    validate_relationship_payload,
)
from services.memory_service import (
    create_memory,
    delete_memory,
    get_memory_by_id,
    update_memory,
)
from services.rag_service import NO_MEMORY_RESPONSE, ask_recallme


class _FakeGeminiClient:
    def __init__(self, reply_text: str | None = None, error: Exception | None = None) -> None:
        self.reply_text = reply_text
        self.error = error
        self.calls: list[dict[str, object]] = []
        self.models = self

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.reply_text)


@pytest.fixture()
def stores(tmp_path: Path) -> tuple[Path, Path]:
    db_file = tmp_path / "p7_conn.db"
    chroma_dir = tmp_path / "p7_conn_chroma"
    init_db(db_file)
    return db_file, chroma_dir


def test_relationship_creation_validation_duplicates_and_self_check(
    stores: tuple[Path, Path],
) -> None:
    """Validate relationship types, confidence bounds, duplicate prevention, and self-link blocking."""
    db_file, chroma_dir = stores

    m1 = create_memory(
        title="Python Course",
        original_content="Rohan recommended Python for Everybody.",
        category="Education",
        person="Rohan",
        tags="python, course",
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m2 = create_memory(
        title="FastAPI Side Project",
        original_content="Using Python OOP and REST patterns from the course.",
        category="Career",
        tags="python, project",
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    # Validation checks
    assert normalize_relationship_type("recommended_by") == "Recommended by"
    with pytest.raises(ValueError, match="Unsupported relationship type"):
        normalize_relationship_type("Invented Link")

    assert validate_confidence_score(0.875) == 0.875
    for bad_conf in (-0.1, 1.2, math.nan, True):
        with pytest.raises(ValueError):
            validate_confidence_score(bad_conf)

    # Self-relationship blocked in Python & SQLite CHECK constraint
    with pytest.raises(ValueError, match="Self-referencing"):
        create_or_update_relationship(
            source_memory_id=m1.id,
            target_memory_id=m1.id,
            relationship_type="Related to",
            explanation="Self",
            confidence=0.9,
            db_path=db_file,
        )
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db_file) as conn:
            conn.execute(
                """
                INSERT INTO memory_relationships (
                    source_memory_id, target_memory_id, relationship_type,
                    explanation, confidence, created_at, updated_at
                )
                VALUES (?, ?, 'Related to', 'self', 0.9, '2026-01-01', '2026-01-01')
                """,
                (m1.id, m1.id),
            )

    # Create relationship & prevent exact duplicate (updates instead of adding 2nd row)
    rel1 = create_or_update_relationship(
        source_memory_id=m2.id,
        target_memory_id=m1.id,
        relationship_type="Learned from",
        explanation="FastAPI project applies Python OOP from the course.",
        confidence=0.82,
        db_path=db_file,
    )
    rel1_updated = create_or_update_relationship(
        source_memory_id=m2.id,
        target_memory_id=m1.id,
        relationship_type="Learned from",
        explanation="FastAPI side project builds directly on Python course concepts.",
        confidence=0.91,
        db_path=db_file,
    )
    assert rel1_updated.id == rel1.id
    assert rel1_updated.confidence == pytest.approx(0.91)
    assert len(list_all_relationships(db_path=db_file)) == 1

    # Symmetric duplicate prevention for "Related to"
    sym1 = create_or_update_relationship(
        source_memory_id=m1.id,
        target_memory_id=m2.id,
        relationship_type="Related to",
        explanation="Both cover Python programming.",
        confidence=0.75,
        db_path=db_file,
    )
    sym2 = create_or_update_relationship(
        source_memory_id=m2.id,
        target_memory_id=m1.id,
        relationship_type="Related to",
        explanation="Both cover Python programming and projects.",
        confidence=0.85,
        db_path=db_file,
    )
    assert sym1.id == sym2.id
    assert len(list_all_relationships(db_path=db_file)) == 2

    # Related retrieval works from either side (outgoing + incoming)
    from_m1 = get_related_memories(m1.id, db_path=db_file)
    assert len(from_m1) == 2
    assert all(item["related_memory"].id == m2.id for item in from_m1)


def test_relationship_discovery_evidence_gate_malformed_json_and_api_errors(
    stores: tuple[Path, Path],
) -> None:
    """Discovery filters unrelated candidates, validates Gemini JSON, and survives outages."""
    db_file, chroma_dir = stores

    course_mem = create_memory(
        title="Udemy Python Bootcamp",
        original_content="Rohan suggested Angela Yu Python Bootcamp on Udemy.",
        category="Education",
        person="Rohan",
        tags="python, udemy",
        entities={"people": ["Rohan"], "organizations": ["Udemy"], "technologies": ["Python"]},
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    grocery_mem = create_memory(
        title="Weekly Grocery List",
        original_content="Buy almond milk, spinach, tomatoes, and sourdough bread.",
        category="Shopping",
        tags="groceries",
        entities={"places": ["Supermarket"]},
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    project_mem = create_memory(
        title="RecallMe CLI Tool",
        original_content="Built a CLI tool in Python applying patterns from Angela Yu Python Bootcamp.",
        category="Career",
        tags="python, cli",
        entities={"technologies": ["Python"], "projects": ["RecallMe CLI"]},
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    # 1. Malformed Gemini response -> 0 bad links, never crashes
    bad_validate = validate_relationship_payload(
        json.dumps(
            {
                "connections": [
                    {"target_memory_id": project_mem.id, "relationship_type": "Learned from", "explanation": "self!", "confidence": 0.9},
                    {"target_memory_id": 99999, "relationship_type": "Related to", "explanation": "hallucinated id", "confidence": 0.9},
                    {"target_memory_id": course_mem.id, "relationship_type": "FakeType", "explanation": "bad type", "confidence": 0.9},
                    {"target_memory_id": course_mem.id, "relationship_type": "Related to", "explanation": "too low", "confidence": 0.2},
                    {"target_memory_id": course_mem.id, "relationship_type": "Learned from", "explanation": "", "confidence": 0.9},
                ]
            }
        ),
        source_memory_id=project_mem.id,
        allowed_target_ids={course_mem.id},
    )
    assert bad_validate == []
    assert validate_relationship_payload("not json {{{", source_memory_id=project_mem.id, allowed_target_ids={course_mem.id}) == []

    # 2. Gemini API failure during discovery -> handles cleanly & creates 0 invalid edges
    failing_llm = _FakeGeminiClient(error=RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert (
        discover_relationships_for_memory(
            project_mem, db_path=db_file, chroma_dir=chroma_dir, llm_client=failing_llm
        )
        == []
    )
    assert get_related_memories(project_mem.id, db_path=db_file) == []

    # 3. Valid Gemini classification -> unrelated Grocery memory is NOT sent; valid edge saved
    valid_llm = _FakeGeminiClient(
        reply_text=json.dumps(
            {
                "connections": [
                    {
                        "target_memory_id": course_mem.id,
                        "relationship_type": "Learned from",
                        "explanation": "RecallMe CLI uses Python patterns learned from Udemy Python Bootcamp.",
                        "confidence": 0.89,
                    }
                ]
            }
        )
    )
    saved_rels = discover_relationships_for_memory(
        project_mem, db_path=db_file, chroma_dir=chroma_dir, llm_client=valid_llm
    )
    assert len(saved_rels) == 1
    assert saved_rels[0].relationship_type == "Learned from"
    assert len(valid_llm.calls) == 1
    assert grocery_mem.title not in str(valid_llm.calls[0]["contents"])
    # Original memory content strictly preserved
    assert (
        get_memory_by_id(project_mem.id, db_path=db_file).original_content  # type: ignore[union-attr]
        == project_mem.original_content
    )


def test_memory_update_and_delete_cleanup_relationships(stores: tuple[Path, Path]) -> None:
    """Deleting a memory cascades relationships; updating refreshes connections cleanly."""
    db_file, chroma_dir = stores

    m_a = create_memory(
        title="Docker Guide",
        original_content="Containerize Python apps with Docker Compose.",
        category="Education",
        tags="docker, python",
        entities={"technologies": ["Docker", "Python"]},
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m_b = create_memory(
        title="Deployment Runbook",
        original_content="Deploy RecallMe service using Docker Compose.",
        category="Career",
        tags="docker, deploy",
        entities={"technologies": ["Docker"]},
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    rel = create_or_update_relationship(
        source_memory_id=m_b.id,
        target_memory_id=m_a.id,
        relationship_type="Used in",
        explanation="Docker Compose guide is used in deployment runbook.",
        confidence=0.86,
        db_path=db_file,
    )
    assert len(get_related_memories(m_a.id, db_path=db_file)) == 1

    # Update m_b with refreshed discovery -> replaces stale link cleanly
    refresh_llm = _FakeGeminiClient(
        reply_text=json.dumps(
            {
                "connections": [
                    {
                        "target_memory_id": m_a.id,
                        "relationship_type": "Related to",
                        "explanation": "Updated runbook references the Docker guide.",
                        "confidence": 0.92,
                    }
                ]
            }
        )
    )
    update_memory(
        memory_id=m_b.id,
        title="Updated Deployment Runbook",
        original_content="Deploy RecallMe using Docker Compose v2.",
        category="Career",
        tags="docker, deploy",
        discover_connections=True,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=refresh_llm,
    )
    updated_rels = get_related_memories(m_b.id, db_path=db_file)
    assert len(updated_rels) == 1
    assert updated_rels[0]["relationship_type"] == "Related to"
    assert updated_rels[0]["relationship"].id != rel.id

    # Deleting m_a cascades and removes the relationship row cleanly
    assert delete_memory(m_a.id, db_path=db_file, chroma_dir=chroma_dir) is True
    assert list_all_relationships(db_path=db_file) == []
    assert clear_relationships_for_memory(m_b.id, db_path=db_file) == 0


def test_ui_related_memories_view_and_details_dialog_apptest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Related Memories explorer page, Memory Details Related section, and RAG fallback."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import services.llm_service as llm_module
    import utils.config as config_module

    test_db = tmp_path / "ui_conn.db"
    test_chroma = tmp_path / "ui_conn_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-conn-ui-key")
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", "fake-conn-ui-key")

    m1 = create_memory(
        title="SQL Window Course",
        original_content="Completed SQL window functions lesson.",
        category="Education",
        tags="sql",
        auto_enrich=False,
    )
    m2 = create_memory(
        title="Analytics Dashboard Query",
        original_content="Wrote RANK() OVER SQL query for analytics dashboard.",
        category="Career",
        tags="sql, analytics",
        auto_enrich=False,
    )
    rel = create_or_update_relationship(
        source_memory_id=m2.id,
        target_memory_id=m1.id,
        relationship_type="Learned from",
        explanation="Analytics query uses SQL window functions from the course.",
        confidence=0.90,
        db_path=test_db,
    )

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()

    # Open dedicated Related Memories page
    at.sidebar.radio[0].set_value("Related Memories").run()
    assert not at.exception
    rendered_md = "\n".join(m.value for m in at.markdown)
    assert "SQL Window Course" in rendered_md
    assert "Analytics Dashboard Query" in rendered_md
    assert "Learned from" in rendered_md
    assert "90% confidence" in rendered_md

    # Open Details dialog for m1 via open_memory_dialog_id -> displays Related Memories + Open button
    at.session_state["open_memory_dialog_id"] = m1.id
    at.run()
    assert not at.exception

    # Delete relationship cleanly from Related Memories view
    at.sidebar.radio[0].set_value("Related Memories").run()
    del_btn = [b for b in at.button if b.key == f"rel_del_btn_{rel.id}"][0]
    del_btn.click().run()
    assert not at.exception
    assert list_all_relationships(db_path=test_db) == []

    # Test Discover Connections button cleanly via mocked Gemini
    monkeypatch.setattr(
        llm_module.genai,
        "Client",
        lambda api_key, **kwargs: _FakeGeminiClient(
            reply_text=json.dumps(
                {
                    "connections": [
                        {
                            "target_memory_id": m1.id,
                            "relationship_type": "Used in",
                            "explanation": "Both relate to SQL analytics.",
                            "confidence": 0.80,
                        }
                    ]
                }
            )
        ),
    )
    disc_btn = [b for b in at.button if b.key == "rel_discover_now_btn"][0]
    disc_btn.click().run()
    assert not at.exception
    assert len(list_all_relationships(db_path=test_db)) >= 1

    # Preserve exact RAG no-memory fallback
    miss = ask_recallme(
        question="What is my scuba license expiration date?",
        db_path=test_db,
        chroma_dir=test_chroma,
        api_key="fake-conn-ui-key",
        llm_client=_FakeGeminiClient("Should not be called"),
    )
    assert miss.answer == NO_MEMORY_RESPONSE
    assert delete_relationship(999999, db_path=test_db) is False
    assert discover_all_missing_relationships(db_path=test_db, chroma_dir=test_chroma, llm_client=None)["memories_scanned"] == 2
