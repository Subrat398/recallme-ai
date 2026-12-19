"""Automated tests for the production UI redesign, tag/sort filters, and connection checks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import pytest

from database.db import init_db
from services.llm_service import check_gemini_connection
from services.memory_service import create_memory, list_all_tags, list_memories
from services.rag_service import list_chat_history


class _FakeModels:
    def __init__(self, reply: str | None = "OK", err: Exception | None = None) -> None:
        self._reply = reply
        self._err = err

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        if self._err is not None:
            raise self._err
        return SimpleNamespace(text=self._reply)


class _FakeClient:
    def __init__(self, reply: str | None = "OK", err: Exception | None = None) -> None:
        self.models = _FakeModels(reply=reply, err=err)


def test_tag_filter_and_sort_order(tmp_path: Path) -> None:
    """Verify All Memories tag filtering, tag listing, and newest/oldest sorting."""
    db_file = tmp_path / "tags_sort.db"
    chroma_dir = tmp_path / "tags_sort_chroma"
    init_db(db_file)

    m1 = create_memory(
        title="First Note",
        original_content="Earlier python note.",
        category="Education",
        tags="python, basics",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m2 = create_memory(
        title="Second Note",
        original_content="Later sql note.",
        category="Education",
        tags="sql",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    assert list_all_tags(db_path=db_file) == ["basics", "python", "sql"]
    assert [m.id for m in list_memories(tag="python", db_path=db_file)] == [m1.id]
    assert [m.id for m in list_memories(sort_order="newest", db_path=db_file)] == [m2.id, m1.id]
    assert [m.id for m in list_memories(sort_order="oldest", db_path=db_file)] == [m1.id, m2.id]


def test_check_gemini_connection_helper() -> None:
    """Verify connection checker handles success and classified errors cleanly."""
    ok, msg = check_gemini_connection(
        api_key="fake-key",
        model="gemini-3.5-flash-lite",
        client=_FakeClient(reply="OK"),
    )
    assert ok is True
    assert "gemini-3.5-flash-lite" in msg

    ok_err, err_msg = check_gemini_connection(
        api_key="fake-key",
        model="gemini-3.5-flash-lite",
        client=_FakeClient(err=RuntimeError("401 API_KEY_INVALID")),
    )
    assert ok_err is False
    assert "GEMINI_API_KEY" in err_msg


def test_redesigned_ui_chat_welcome_new_chat_retry_and_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty chat welcome, suggested cards, New Chat, error retry, and all pages."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import services.llm_service as llm_module
    import utils.config as config_module

    test_db = tmp_path / "redesign_ui.db"
    test_chroma = tmp_path / "redesign_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    secret_sentinel = "SECRET_SENTINEL_NEVER_SHOW"
    monkeypatch.setenv("GEMINI_API_KEY", secret_sentinel)
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", secret_sentinel)

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Ask RecallMe AI"
    welcome_md = "\n".join(m.value for m in at.markdown)
    assert "Your second brain, ready when you are." in welcome_md
    assert "Ask anything about the information you've saved." in welcome_md

    # Click suggested question card -> saves fallback chat & shows in sidebar Recent Chats
    sug_btn = [b for b in at.button if "Learning & Courses" in b.label][0]
    sug_btn.click().run()
    assert not at.exception
    assert len(list_chat_history(db_path=test_db)) == 1
    assert any(b.key and b.key.startswith("sidebar_chat_") for b in at.sidebar.button)

    # New Chat button clears visible chat without deleting SQLite history
    new_chat_btn = [b for b in at.sidebar.button if b.key == "sidebar_new_chat"][0]
    new_chat_btn.click().run()
    assert not at.exception
    assert len(list_chat_history(db_path=test_db)) == 1
    assert "Your second brain, ready when you are." in "\n".join(m.value for m in at.markdown)

    # Create a memory and simulate a Gemini error -> verify Retry button appears & works
    create_memory(
        title="SQL Book",
        original_content="Want to buy SQL Antipatterns.",
        category="Shopping",
        tags="sql, book",
    )
    monkeypatch.setattr(
        llm_module.genai,
        "Client",
        lambda api_key, **kwargs: _FakeClient(err=RuntimeError("503 temporary glitch")),
    )
    at.chat_input[0].set_value("Which SQL book did I want to buy?").run()
    assert not at.exception
    assert any(b.key == "rag_retry_btn" for b in at.button)

    # Now mock Gemini success and click Retry
    monkeypatch.setattr(
        llm_module.genai,
        "Client",
        lambda api_key, **kwargs: _FakeClient(reply="You wanted to buy SQL Antipatterns."),
    )
    retry_btn = [b for b in at.button if b.key == "rag_retry_btn"][0]
    retry_btn.click().run()
    assert not at.exception
    assert "SQL Antipatterns" in "\n".join(m.value for m in at.markdown)

    # Verify all remaining pages render cleanly and Settings never leaks API key
    for page in ["Dashboard", "Add Memory", "Search Memories", "All Memories", "Daily Summary", "Settings"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on {page}: {at.exception}"
        assert secret_sentinel not in "\n".join(m.value for m in at.markdown)

    # Test API Connection button in Settings
    conn_btn = [b for b in at.button if "Test API Connection" in b.label][0]
    conn_btn.click().run()
    assert not at.exception
    assert any("Connected successfully" in s.value for s in at.success)
