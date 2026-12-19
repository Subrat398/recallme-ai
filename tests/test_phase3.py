"""Automated tests for RecallMe AI Phase 3 (RAG Q&A, LLM mocks, Sources, Chat History)."""

from __future__ import annotations

from pathlib import Path
import socket
from types import SimpleNamespace
import pytest

from database.db import init_db
from services.llm_service import (
    LLMAuthError,
    LLMConfigurationError,
    LLMModelNotFoundError,
    LLMNetworkError,
    LLMQuotaError,
    LLMServiceError,
    NO_MEMORY_RESPONSE,
    generate_grounded_answer,
)
from services.memory_service import create_memory
from services.rag_service import (
    ask_recallme,
    clear_chat_history,
    list_chat_history,
    save_chat_message,
)


class _FakeModels:
    """Fake Gemini models namespace for zero-cost offline testing."""

    def __init__(self, reply_text: str | None = None, error: Exception | None = None) -> None:
        self._reply_text = reply_text
        self._error = error
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return SimpleNamespace(text=self._reply_text)


class _FakeGeminiClient:
    """Fake google.genai.Client stub."""

    def __init__(self, reply_text: str | None = None, error: Exception | None = None) -> None:
        self.models = _FakeModels(reply_text=reply_text, error=error)


@pytest.fixture()
def isolated_rag_stores(tmp_path: Path) -> tuple[Path, Path]:
    """Create isolated SQLite DB and ChromaDB directories for Phase 3 testing."""
    db_file = tmp_path / "phase3_test.db"
    chroma_dir = tmp_path / "phase3_chroma"
    init_db(db_file)
    return db_file, chroma_dir


def test_rag_retrieves_memory_generates_answer_and_returns_sources(
    isolated_rag_stores: tuple[Path, Path],
) -> None:
    """Verify retrieval, grounded LLM answer, source metadata, and chat_history persistence."""
    db_file, chroma_dir = isolated_rag_stores

    saved_mem = create_memory(
        title="Friend Python Course Recommendation",
        original_content="Today Rohan recommended the '100 Days of Code: Python' course on Udemy.",
        category="Education",
        person="Rohan",
        tags="python, course, udemy",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    fake_client = _FakeGeminiClient(
        reply_text="Rohan recommended the '100 Days of Code: Python' course on Udemy."
    )

    response = ask_recallme(
        question="Which Python course did my friend recommend?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-test-key",
        llm_client=fake_client,
    )

    assert response.error is None
    assert response.found is True
    assert "100 Days of Code: Python" in response.answer
    assert len(response.sources) == 1
    assert response.sources[0].memory_id == saved_mem.id
    assert response.sources[0].title == "Friend Python Course Recommendation"
    assert response.sources[0].created_at == saved_mem.created_at
    assert "100 Days of Code" in response.sources[0].snippet

    # Verify the retrieved memory content was passed as context to the LLM
    assert len(fake_client.models.calls) == 1
    sent_prompt = str(fake_client.models.calls[0]["contents"])
    assert "Rohan" in sent_prompt
    assert "100 Days of Code: Python" in sent_prompt

    # Verify Q&A persisted in SQLite chat_history
    history = list_chat_history(db_path=db_file)
    assert len(history) == 1
    assert history[0].id == response.chat_id
    assert history[0].question == "Which Python course did my friend recommend?"
    assert "100 Days of Code: Python" in history[0].answer


def test_no_memory_fallback_when_no_relevant_memories_exist(
    isolated_rag_stores: tuple[Path, Path],
) -> None:
    """Empty or unrelated memory stores must return the exact no-memory fallback."""
    db_file, chroma_dir = isolated_rag_stores

    create_memory(
        title="Grocery List",
        original_content="Buy apples, oat milk, and coffee beans.",
        category="Shopping",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    fake_client = _FakeGeminiClient(reply_text="Should not even be called")
    response = ask_recallme(
        question="What is my passport renewal appointment date?",
        min_score=0.35,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-test-key",
        llm_client=fake_client,
    )

    assert response.error is None
    assert response.found is False
    assert response.answer == NO_MEMORY_RESPONSE
    assert response.sources == []
    assert len(fake_client.models.calls) == 0

    history = list_chat_history(db_path=db_file)
    assert len(history) == 1
    assert history[0].answer == NO_MEMORY_RESPONSE


def test_no_memory_fallback_when_llm_declines_context(
    isolated_rag_stores: tuple[Path, Path],
) -> None:
    """If retrieved memories lack the exact answer, return exact fallback with no sources."""
    db_file, chroma_dir = isolated_rag_stores

    create_memory(
        title="Python Course Note",
        original_content="Rohan recommended a Python course on Udemy.",
        category="Education",
        person="Rohan",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    fake_client = _FakeGeminiClient(reply_text=NO_MEMORY_RESPONSE)
    response = ask_recallme(
        question="What is Rohan's phone number for the Python course?",
        min_score=0.1,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-test-key",
        llm_client=fake_client,
    )

    assert response.error is None
    assert response.found is False
    assert response.answer == NO_MEMORY_RESPONSE
    assert response.sources == []


def test_missing_api_key_and_api_error_handling(
    isolated_rag_stores: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing API keys and API exceptions must return clean errors without saving junk chat rows."""
    db_file, chroma_dir = isolated_rag_stores
    import utils.config as config_module

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", "")

    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        generate_grounded_answer(
            question="Which book did I want?",
            context_blocks=["Title: Book Note\nContent: Designing Data-Intensive Applications"],
        )

    create_memory(
        title="Book Note",
        original_content="Want to buy Designing Data-Intensive Applications.",
        category="Shopping",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    # Missing key through ask_recallme returns structured error and does not save to chat_history
    missing_resp = ask_recallme(
        question="Which book did I want to buy?",
        min_score=0.1,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert missing_resp.error is not None
    assert "GEMINI_API_KEY" in missing_resp.error
    assert list_chat_history(db_path=db_file) == []

    # Simulated API failure
    failing_client = _FakeGeminiClient(error=RuntimeError("429 Quota exceeded"))
    with pytest.raises(LLMServiceError, match="Quota exceeded"):
        generate_grounded_answer(
            question="Which book did I want?",
            context_blocks=["Title: Book Note"],
            api_key="fake-key",
            client=failing_client,
        )

    api_err_resp = ask_recallme(
        question="Which book did I want to buy?",
        min_score=0.1,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=failing_client,
    )
    assert api_err_resp.error is not None
    assert "Quota exceeded" in api_err_resp.error
    assert list_chat_history(db_path=db_file) == []


def test_chat_history_crud(isolated_rag_stores: tuple[Path, Path]) -> None:
    """Verify saving, listing chronologically, and clearing chat_history."""
    db_file, _ = isolated_rag_stores

    m1 = save_chat_message("First question?", "First answer.", db_path=db_file)
    m2 = save_chat_message("Second question?", "Second answer.", db_path=db_file)

    history = list_chat_history(limit=10, db_path=db_file)
    assert [m.id for m in history] == [m1.id, m2.id]
    assert history[0].question == "First question?"
    assert history[1].answer == "Second answer."

    removed = clear_chat_history(db_path=db_file)
    assert removed == 2
    assert list_chat_history(db_path=db_file) == []


def test_ask_recallme_page_in_streamlit_apptest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Ask RecallMe AI UI renders answers, sources, and chat history via mocked Gemini."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import services.llm_service as llm_module
    import utils.config as config_module

    test_db = tmp_path / "ui_p3.db"
    test_chroma = tmp_path / "ui_p3_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-ui-test-key")
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", "fake-ui-test-key")

    fake_client = _FakeGeminiClient(
        reply_text="Your colleague Priya recommended Mode Analytics for SQL practice."
    )
    monkeypatch.setattr(
        llm_module.genai, "Client", lambda api_key, **kwargs: fake_client
    )

    create_memory(
        title="SQL Practice Recommendation",
        original_content="Colleague Priya suggested Mode Analytics SQL tutorial.",
        category="Education",
        person="Priya",
        tags="sql, tutorial",
    )

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Ask RecallMe AI").run()
    assert not at.exception

    at.chat_input[0].set_value("Which SQL resource did Priya recommend?").run()
    assert not at.exception

    # Verify answer and source citation rendered in chat UI
    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "Mode Analytics" in all_markdown
    assert "SQL Practice Recommendation" in all_markdown
    assert len(list_chat_history(db_path=test_db)) == 1


def test_error_classification_for_dns_auth_quota_model_and_generic() -> None:
    """Verify clear distinction between DNS/network, invalid key, quota, model, and generic errors."""
    dns_client = _FakeGeminiClient(
        error=socket.gaierror(8, "nodename nor servname provided, or not known")
    )
    with pytest.raises(LLMNetworkError, match="Network/DNS error"):
        generate_grounded_answer(
            question="Q?",
            context_blocks=["Ctx"],
            api_key="fake-key",
            client=dns_client,
        )

    auth_client = _FakeGeminiClient(error=RuntimeError("401 API_KEY_INVALID"))
    with pytest.raises(LLMAuthError, match="GEMINI_API_KEY"):
        generate_grounded_answer(
            question="Q?",
            context_blocks=["Ctx"],
            api_key="fake-key",
            client=auth_client,
        )

    quota_client = _FakeGeminiClient(error=RuntimeError("429 RESOURCE_EXHAUSTED"))
    with pytest.raises(LLMQuotaError, match="quota"):
        generate_grounded_answer(
            question="Q?",
            context_blocks=["Ctx"],
            api_key="fake-key",
            client=quota_client,
        )

    model_client = _FakeGeminiClient(
        error=RuntimeError("404 NOT_FOUND: models/gemini-2.5-flash is no longer available")
    )
    with pytest.raises(LLMModelNotFoundError, match="no longer available"):
        generate_grounded_answer(
            question="Q?",
            context_blocks=["Ctx"],
            api_key="fake-key",
            client=model_client,
        )

    generic_client = _FakeGeminiClient(error=RuntimeError("500 Internal server glitch"))
    with pytest.raises(LLMServiceError, match="Gemini API error"):
        generate_grounded_answer(
            question="Q?",
            context_blocks=["Ctx"],
            api_key="fake-key",
            client=generic_client,
        )
