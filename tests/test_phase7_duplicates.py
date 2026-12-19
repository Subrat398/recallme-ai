"""Phase 7 Update 2 tests: Intelligent Duplicate Detection, Review UI, & Safe Memory Merging."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import pytest

from components.duplicate_review import discard_pending_memory
from database.db import get_connection, init_db
from services.duplicate_service import (
    check_duplicate_memory,
    cleanup_staged_upload,
    get_merge_history,
    merge_memories,
)
from services.embedding_service import semantic_search
from services.memory_service import create_memory, get_memory_by_id, list_memories
from services.rag_service import NO_MEMORY_RESPONSE, ask_recallme
from services.search_service import keyword_search
from utils import config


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
def stores(tmp_path: Path) -> tuple[Path, Path, Path]:
    db_file = tmp_path / "p7_dup.db"
    chroma_dir = tmp_path / "p7_dup_chroma"
    uploads_dir = tmp_path / "p7_dup_uploads"
    init_db(db_file)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return db_file, chroma_dir, uploads_dir


def test_duplicate_detection_levels_and_disabled_mode(
    stores: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detect exact/high, medium, and low similarity levels separately and respect disabled flag."""
    db_file, chroma_dir, _ = stores

    seed = create_memory(
        title="Python Recommendation",
        original_content="Today Rohan suggested the 100 Days of Code Python course on Udemy.",
        category="Education",
        person="Rohan",
        tags="python, udemy",
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    # 1. Exact duplicate -> high + is_exact_match
    exact = check_duplicate_memory(
        title="Python Recommendation",
        content="Today Rohan suggested the 100 Days of Code Python course on Udemy.",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert exact["level"] == "high"
    assert exact["has_duplicates"] is True
    assert exact["best_match"]["memory"].id == seed.id
    assert exact["best_match"]["is_exact_match"] is True

    # 2. High-similarity paraphrase -> high
    high_dup = check_duplicate_memory(
        title="Udemy Python Course",
        content="Rohan recommended doing the 100 Days of Code Python bootcamp on Udemy.",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert high_dup["level"] == "high"
    assert high_dup["best_match"]["memory"].id == seed.id
    # Semantic cosine [0..1] and Cross-Encoder logit remain distinct fields
    assert 0.0 <= high_dup["best_match"]["semantic_score"] <= 1.0
    assert high_dup["best_match"]["rerank_score"] is not None

    # 3. Medium-similarity related memory with genuinely new details -> medium
    med_dup = check_duplicate_memory(
        title="Udemy Promo Code",
        content="Rohan also shared a Udemy Python promo code PY50 for Angela Yu course.",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert med_dup["level"] == "medium"
    assert med_dup["has_duplicates"] is True

    # 4. Low-similarity unrelated memory -> low
    low_dup = check_duplicate_memory(
        title="Grocery Shopping List",
        content="Buy oat milk, bananas, almonds, and espresso beans.",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert low_dup["level"] == "low"
    assert low_dup["has_duplicates"] is False
    assert low_dup["candidates"] == []

    # Disabled duplicate detection skips checks cleanly
    monkeypatch.setattr(config, "DUPLICATE_DETECTION_ENABLED", False)
    disabled = check_duplicate_memory(
        title="Python Recommendation",
        content="Today Rohan suggested the 100 Days of Code Python course on Udemy.",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert disabled["enabled"] is False
    assert disabled["has_duplicates"] is False


def test_merge_memories_with_and_without_gemini_preserves_id_date_tags_entities_and_sync(
    stores: tuple[Path, Path, Path],
) -> None:
    """Merge combines facts, tags, entities, and audit history while syncing FTS5 and ChromaDB."""
    db_file, chroma_dir, _ = stores

    orig = create_memory(
        title="Udemy Python Course",
        original_content="Rohan suggested 100 Days of Code Python course on Udemy.",
        category="Education",
        person="Rohan",
        tags="python, udemy",
        entities={"people": ["Rohan"], "organizations": ["Udemy"], "technologies": ["Python"]},
        summary="Rohan recommended 100 Days of Code Python course on Udemy.",
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    mock_merge_llm = _FakeGeminiClient(
        reply_text=json.dumps(
            {
                "summary": "Rohan suggested 100 Days of Code on Udemy with discount code PY50 valid until Oct 30.",
                "tags": ["python", "udemy", "discount", "course"],
                "entities": {
                    "people": ["Rohan"],
                    "organizations": ["Udemy"],
                    "technologies": ["Python"],
                    "dates": ["Oct 30"],
                },
            }
        )
    )

    merged_res = merge_memories(
        target_memory_id=orig.id,
        new_title="Udemy Discount Code",
        new_content="Discount voucher PY50 valid until Oct 30 on Coursera and Udemy.",
        new_person="Rohan, Priya",
        new_tags="voucher, udemy",
        new_entities={"organizations": ["Coursera"], "dates": ["Oct 30"]},
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=mock_merge_llm,
    )
    merged = merged_res["memory"]

    # Preserves ID, creation timestamp, original content, and adds new content
    assert merged.id == orig.id
    assert merged.created_at == orig.created_at
    assert "100 Days of Code Python course on Udemy" in merged.original_content
    assert "Discount voucher PY50" in merged.original_content
    assert "Oct 30" in merged.summary
    assert merged.tags == ["course", "discount", "python", "udemy", "voucher"]
    assert set(merged.entities["organizations"]) == {"Coursera", "Udemy"}
    assert merged.entities["dates"] == ["Oct 30"]
    assert "Priya" in merged.person

    # Audit history recorded cleanly
    history = get_merge_history(orig.id, db_path=db_file)
    assert len(history) == 1
    assert history[0].target_memory_id == orig.id
    assert "PY50" in history[0].added_content

    # Both SQLite FTS5 and ChromaDB remain synchronized with merged facts
    assert keyword_search("PY50", db_path=db_file)[0]["memory_id"] == orig.id
    assert semantic_search("discount voucher PY50", chroma_dir=chroma_dir)[0]["memory_id"] == orig.id

    # Fallback merge when Gemini fails / unavailable (never loses data or fails merge)
    failing_llm = _FakeGeminiClient(error=RuntimeError("429 RESOURCE_EXHAUSTED"))
    res_no_ai = merge_memories(
        target_memory_id=orig.id,
        new_title="Extra Module Note",
        new_content="Includes Flask capstone project ZETA-99.",
        new_tags="flask",
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=failing_llm,
    )
    merged2 = res_no_ai["memory"]
    assert res_no_ai["used_ai_summary"] is False
    assert "ZETA-99" in merged2.original_content
    assert "flask" in merged2.tags
    assert "python" in merged2.tags
    assert keyword_search("ZETA-99", db_path=db_file)[0]["memory_id"] == orig.id
    assert len(get_merge_history(orig.id, db_path=db_file)) == 2


def test_merge_sqlite_rollback_on_failure_and_upload_cleanup(
    stores: tuple[Path, Path, Path],
) -> None:
    """SQLite error mid-merge rolls back all tables cleanly; discard cleans staged uploads."""
    db_file, chroma_dir, uploads_dir = stores

    orig = create_memory(
        title="Original Stable Note",
        original_content="Initial stable fact alpha.",
        category="Ideas",
        tags="alpha",
        entities={"projects": ["AlphaProject"]},
        summary="Initial stable fact alpha.",
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    staged = uploads_dir / "temp_stage_note.png"
    staged.write_bytes(b"temporary image payload")
    assert staged.exists()

    def _boom(_conn: sqlite3.Connection) -> None:
        raise sqlite3.OperationalError("simulated failure before commit")

    with pytest.raises(sqlite3.OperationalError, match="simulated failure"):
        merge_memories(
            target_memory_id=orig.id,
            new_title="Corrupt Update",
            new_content="Must not persist beta999.",
            new_tags="beta",
            new_entities={"projects": ["BetaProject"]},
            staged_upload_path=staged,
            db_path=db_file,
            chroma_dir=chroma_dir,
            llm_client=_FakeGeminiClient(error=RuntimeError("offline")),
            _transaction_hook=_boom,
        )

    # Original record, tags, entities, FTS5, and merge history must be 100% unchanged
    after = get_memory_by_id(orig.id, db_path=db_file)
    assert after is not None
    assert after.original_content == "Initial stable fact alpha."
    assert after.tags == ["alpha"]
    assert after.entities == {"projects": ["AlphaProject"]}
    assert keyword_search("beta999", db_path=db_file) == []
    assert get_merge_history(orig.id, db_path=db_file) == []

    # Discard candidate cleans up staged upload cleanly
    discard_pending_memory({"staged_path": str(staged)})
    assert not staged.exists()
    assert cleanup_staged_upload(staged) is False


def test_ui_duplicate_review_save_anyway_discard_and_merge_apptest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Duplicate Review UI triggers Save Anyway, Discard, and Merge actions cleanly."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import services.llm_service as llm_module
    import utils.config as config_module

    test_db = tmp_path / "ui_dup.db"
    test_chroma = tmp_path / "ui_dup_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-dup-ui-key")
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", "fake-dup-ui-key")

    mock_json = json.dumps(
        {
            "summary": "Rohan recommended 100 Days of Code Python course on Udemy with code PY50.",
            "tags": ["python", "udemy", "course"],
            "entities": {"people": ["Rohan"], "organizations": ["Udemy"], "technologies": ["Python"]},
        }
    )
    monkeypatch.setattr(
        llm_module.genai,
        "Client",
        lambda api_key, **kwargs: _FakeGeminiClient(reply_text=mock_json),
    )

    base_mem = create_memory(
        title="Python Course Recommendation",
        original_content="Today Rohan suggested the 100 Days of Code Python course on Udemy.",
        category="Education",
        person="Rohan",
        tags="python, udemy",
    )

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    at.sidebar.radio[0].set_value("Add Memory").run()

    # 1. Submit duplicate -> queues review panel -> click Discard New Memory
    at.text_input[0].set_value("Python Course Duplicate")
    at.text_area[0].set_value("Rohan recommended doing the 100 Days of Code Python bootcamp on Udemy.")
    [b for b in at.button if "Save Memory" in b.label][0].click().run()
    assert not at.exception
    assert any(b.key == "dup_discard_btn" for b in at.button)

    [b for b in at.button if b.key == "dup_discard_btn"][0].click().run()
    assert not at.exception
    assert len(list_memories(db_path=test_db)) == 1
    assert any("Discarded new memory" in info.value for info in at.info)

    # 2. Submit duplicate again -> click Save Anyway -> creates 2nd memory
    at.text_input[0].set_value("Python Course Copy")
    at.text_area[0].set_value("Rohan recommended doing the 100 Days of Code Python bootcamp on Udemy.")
    [b for b in at.button if "Save Memory" in b.label][0].click().run()
    assert any(b.key == "dup_save_anyway_btn" for b in at.button)

    [b for b in at.button if b.key == "dup_save_anyway_btn"][0].click().run()
    assert not at.exception
    assert len(list_memories(db_path=test_db)) == 2

    # 3. Submit related update -> click Merge Memories -> merges into existing without adding 3rd memory
    at.text_input[0].set_value("Python Promo Update")
    at.text_area[0].set_value("Today Rohan suggested the 100 Days of Code Python course on Udemy plus promo PY50.")
    [b for b in at.button if "Save Memory" in b.label][0].click().run()
    assert any(b.key == "dup_merge_btn" for b in at.button)

    [b for b in at.button if b.key == "dup_merge_btn"][0].click().run()
    assert not at.exception
    assert len(list_memories(db_path=test_db)) == 2
    assert any("Merged new information into Memory #" in s.value for s in at.success)

    # Verify unrelated no-memory RAG fallback stays intact
    miss = ask_recallme(
        question="What is my scuba license expiration date?",
        db_path=test_db,
        chroma_dir=test_chroma,
        api_key="fake-dup-ui-key",
        llm_client=_FakeGeminiClient("Should not be called"),
    )
    assert miss.answer == NO_MEMORY_RESPONSE
    assert base_mem.id in [m.id for m in list_memories(db_path=test_db)]


def test_ui_quick_save_duplicate_review_preserves_conversation_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quick Save reuses duplicate review UI, cleans temp files, and preserves active conversation."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import services.llm_service as llm_module
    import utils.config as config_module

    test_db = tmp_path / "ui_qs_dup.db"
    test_chroma = tmp_path / "ui_qs_chroma"
    test_uploads = tmp_path / "ui_qs_uploads"
    test_uploads.mkdir(parents=True, exist_ok=True)
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setattr(config_module, "UPLOADS_DIR", test_uploads)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-qs-key")
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", "fake-qs-key")

    monkeypatch.setattr(
        llm_module.genai,
        "Client",
        lambda api_key, **kwargs: _FakeGeminiClient(
            reply_text="Rohan suggested Python on Udemy."
        ),
    )

    create_memory(
        title="Udemy Python Course",
        original_content="Today Rohan suggested the 100 Days of Code Python course on Udemy.",
        category="Education",
        person="Rohan",
        tags="python, udemy",
    )

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()

    # Ask an initial chat question to establish active_conversation_id & visible chat history
    at.chat_input[0].set_value("Which Python course did Rohan suggest?").run()
    assert not at.exception
    active_conv_id = at.session_state["active_conversation_id"]
    assert active_conv_id is not None
    assert "Rohan suggested Python on Udemy." in "\n".join(m.value for m in at.markdown)

    # 1. Trigger duplicate via Quick Save inside Ask RecallMe AI -> Discard + temp cleanup
    [ti for ti in at.text_input if ti.key == "quick_attach_title"][0].set_value(
        "Duplicate Udemy Python"
    )
    [ta for ta in at.text_area if ta.key == "quick_attach_body"][0].set_value(
        "Rohan recommended doing the 100 Days of Code Python bootcamp on Udemy."
    )
    [b for b in at.button if b.key == "quick_attach_save"][0].click().run()
    assert not at.exception
    assert any(b.key == "dup_discard_btn" for b in at.button)
    # Active conversation & chat history stay preserved while Duplicate Review is shown
    assert at.session_state["active_conversation_id"] == active_conv_id
    assert "Rohan suggested Python on Udemy." in "\n".join(m.value for m in at.markdown)

    # Simulate a staged temp file attached to pending review -> verify Discard removes it
    temp_staged = test_uploads / "qs_staged_tmp.txt"
    temp_staged.write_text("staged upload bytes")
    at.session_state["pending_duplicate_review"]["staged_path"] = str(temp_staged)

    [b for b in at.button if b.key == "dup_discard_btn"][0].click().run()
    assert not at.exception
    assert not temp_staged.exists()
    assert len(list_memories(db_path=test_db)) == 1
    assert at.session_state["active_conversation_id"] == active_conv_id
    assert "Rohan suggested Python on Udemy." in "\n".join(m.value for m in at.markdown)
    assert [ti for ti in at.text_input if ti.key == "quick_attach_title"][0].value == ""

    # 2. Quick Save duplicate -> Save Anyway -> saves separate memory & preserves conversation
    [ti for ti in at.text_input if ti.key == "quick_attach_title"][0].set_value(
        "Udemy Python Copy"
    )
    [ta for ta in at.text_area if ta.key == "quick_attach_body"][0].set_value(
        "Rohan recommended doing the 100 Days of Code Python bootcamp on Udemy."
    )
    [b for b in at.button if b.key == "quick_attach_save"][0].click().run()
    assert any(b.key == "dup_save_anyway_btn" for b in at.button)

    [b for b in at.button if b.key == "dup_save_anyway_btn"][0].click().run()
    assert not at.exception
    assert len(list_memories(db_path=test_db)) == 2
    assert at.session_state["active_conversation_id"] == active_conv_id
    assert "Rohan suggested Python on Udemy." in "\n".join(m.value for m in at.markdown)

    # 3. Quick Save related note -> Merge Memories -> merges without adding 3rd memory
    monkeypatch.setattr(
        llm_module.genai,
        "Client",
        lambda api_key, **kwargs: _FakeGeminiClient(
            reply_text=json.dumps(
                {
                    "summary": "Rohan recommended Python on Udemy plus promo PY50.",
                    "tags": ["python", "udemy", "promo"],
                    "entities": {"people": ["Rohan"], "organizations": ["Udemy"]},
                }
            )
        ),
    )
    [ti for ti in at.text_input if ti.key == "quick_attach_title"][0].set_value(
        "Udemy Promo PY50"
    )
    [ta for ta in at.text_area if ta.key == "quick_attach_body"][0].set_value(
        "Today Rohan suggested the 100 Days of Code Python course on Udemy with code PY50."
    )
    [b for b in at.button if b.key == "quick_attach_save"][0].click().run()
    assert any(b.key == "dup_merge_btn" for b in at.button)

    [b for b in at.button if b.key == "dup_merge_btn"][0].click().run()
    assert not at.exception
    assert len(list_memories(db_path=test_db)) == 2
    assert at.session_state["active_conversation_id"] == active_conv_id
    assert "Rohan suggested Python on Udemy." in "\n".join(m.value for m in at.markdown)
    assert any("Merged new information into Memory #" in s.value for s in at.success)
