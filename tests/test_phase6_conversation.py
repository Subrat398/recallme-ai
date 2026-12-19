"""Phase 6 Update 3 tests: Contextual Conversation, Query Rewriting, and Isolation."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from types import SimpleNamespace
import pytest

from database.db import init_db
from services.llm_service import (
    NO_MEMORY_RESPONSE,
    QUESTION_REWRITE_SYSTEM_PROMPT,
    needs_question_rewrite,
    rewrite_followup_question,
)
from services.memory_service import create_memory
from services.rag_service import (
    ask_recallme,
    build_conversation_context,
    clear_chat_history,
    create_conversation,
    delete_conversation,
    get_conversation,
    list_chat_history,
    list_conversations,
    save_chat_message,
)


class _RoutedGeminiClient:
    """Mock Gemini client that separates query rewriting from grounded answer calls."""

    def __init__(
        self,
        rewrite_map: dict[str, str] | None = None,
        answer_reply: str = "Grounded answer from memory.",
        rewrite_error: Exception | None = None,
        answer_error: Exception | None = None,
    ) -> None:
        self.rewrite_map = rewrite_map or {}
        self.answer_reply = answer_reply
        self.rewrite_error = rewrite_error
        self.answer_error = answer_error
        self.rewrite_calls: list[str] = []
        self.answer_calls: list[str] = []
        self.models = self

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        contents = str(kwargs.get("contents", ""))
        cfg = kwargs.get("config")
        sys_inst = str(getattr(cfg, "system_instruction", ""))

        if sys_inst == QUESTION_REWRITE_SYSTEM_PROMPT:
            self.rewrite_calls.append(contents)
            if self.rewrite_error is not None:
                raise self.rewrite_error
            for trigger, rewritten in self.rewrite_map.items():
                if f"latest user question: {trigger.lower()}" in contents.lower():
                    return SimpleNamespace(text=rewritten)
            return SimpleNamespace(text="")

        self.answer_calls.append(contents)
        if self.answer_error is not None:
            raise self.answer_error
        return SimpleNamespace(text=self.answer_reply)


@pytest.fixture()
def stores(tmp_path: Path) -> tuple[Path, Path]:
    db_file = tmp_path / "conv_test.db"
    chroma_dir = tmp_path / "conv_chroma"
    init_db(db_file)
    return db_file, chroma_dir


def test_conversation_crud_isolation_and_deletion(stores: tuple[Path, Path]) -> None:
    """Separate conversations must isolate history cleanly and cascade on deletion."""
    db_file, _ = stores

    conv_a = create_conversation("Course Notes", db_path=db_file)
    conv_b = create_conversation("Travel Plans", db_path=db_file)

    save_chat_message("Q A1?", "Ans A1.", conversation_id=conv_a.id, db_path=db_file)
    save_chat_message("Q A2?", "Ans A2.", conversation_id=conv_a.id, db_path=db_file)
    save_chat_message("Q B1?", "Ans B1.", conversation_id=conv_b.id, db_path=db_file)

    hist_a = list_chat_history(conversation_id=conv_a.id, db_path=db_file)
    hist_b = list_chat_history(conversation_id=conv_b.id, db_path=db_file)
    assert [m.question for m in hist_a] == ["Q A1?", "Q A2?"]
    assert [m.question for m in hist_b] == ["Q B1?"]

    convs = list_conversations(db_path=db_file)
    assert len(convs) == 2
    assert get_conversation(conv_a.id, db_path=db_file).message_count == 2  # type: ignore[union-attr]

    # Deleting Conversation A deletes only Conversation A's messages
    assert delete_conversation(conv_a.id, db_path=db_file) is True
    assert list_chat_history(conversation_id=conv_a.id, db_path=db_file) == []
    assert [m.question for m in list_chat_history(conversation_id=conv_b.id, db_path=db_file)] == [
        "Q B1?"
    ]


def test_legacy_chat_history_migration_preserves_existing_rows(tmp_path: Path) -> None:
    """Pre-existing 4-column chat_history rows must migrate safely without data loss."""
    legacy_db = tmp_path / "legacy.db"
    with sqlite3.connect(legacy_db) as conn:
        conn.executescript(
            """
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                original_content TEXT NOT NULL,
                extracted_text TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'Important Information',
                person TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL DEFAULT 'text',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tag_name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE memory_tags (
                memory_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL,
                PRIMARY KEY (memory_id, tag_id)
            );
            CREATE TABLE chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO chat_history (question, answer, created_at)
            VALUES ('Legacy question one?', 'Legacy answer one.', '2026-10-01T10:00:00+05:30');
            INSERT INTO chat_history (question, answer, created_at)
            VALUES ('Legacy question two?', 'Legacy answer two.', '2026-10-01T10:05:00+05:30');
            """
        )

    init_db(legacy_db)
    convs = list_conversations(db_path=legacy_db)
    assert len(convs) == 1
    assert convs[0].title == "Legacy question one?"
    assert convs[0].message_count == 2

    migrated_msgs = list_chat_history(conversation_id=convs[0].id, db_path=legacy_db)
    assert [m.question for m in migrated_msgs] == [
        "Legacy question one?",
        "Legacy question two?",
    ]


def test_context_turn_and_character_limits(stores: tuple[Path, Path]) -> None:
    """Context builder must enforce both turn count and character limits cleanly."""
    db_file, _ = stores
    conv = create_conversation("Limits Test", db_path=db_file)
    for idx in range(1, 7):
        save_chat_message(
            f"Question number {idx} with extra filler words?",
            f"Answer number {idx} with some extra text.",
            conversation_id=conv.id,
            db_path=db_file,
        )

    history = list_chat_history(conversation_id=conv.id, db_path=db_file)
    turn_limited = build_conversation_context(history, max_turns=2, max_chars=2000)
    assert "Question number 5" in turn_limited
    assert "Question number 6" in turn_limited
    assert "Question number 4" not in turn_limited

    char_limited = build_conversation_context(history, max_turns=6, max_chars=120)
    assert len(char_limited) <= 120
    assert "Question number 6" in char_limited


def test_followup_rewriting_pronouns_and_standalone_bypass(stores: tuple[Path, Path]) -> None:
    """Ambiguous follow-ups trigger rewriting; empty history & standalone queries skip rewriting."""
    db_file, chroma_dir = stores

    create_memory(
        title="Python OOP Notes",
        original_content=(
            "Learned Python classes, objects, inheritance, and encapsulation. "
            "Practice building polymorphic class hierarchies next."
        ),
        category="Education",
        tags="python, oop",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    create_memory(
        title="Course Tip",
        original_content="Rahul recommended Python for Everybody course on Coursera.",
        category="Education",
        person="Rahul",
        tags="python, coursera",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    assert needs_question_rewrite("Who recommended it?", has_history=False) is False
    assert needs_question_rewrite("Which of these should I practice?", has_history=True) is True
    assert needs_question_rewrite("What course did Rahul recommend on Coursera?", has_history=True) is False

    gemini = _RoutedGeminiClient(
        rewrite_map={
            "Which of these should I practice?": "Which of Python classes, objects, inheritance, and encapsulation should I practice?",
            "Who recommended it?": "Who recommended Python for Everybody on Coursera?",
        },
        answer_reply="Your Python OOP Notes say to practice building polymorphic class hierarchies.",
    )

    # Turn 1 (no history -> 0 rewrite calls)
    r1 = ask_recallme(
        question="What Python topics did I learn?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert r1.found is True
    assert r1.was_rewritten is False
    assert r1.conversation_id is not None
    assert len(gemini.rewrite_calls) == 0

    # Turn 2 in same conversation -> rewrites "these" and retrieves grounded memory
    r2 = ask_recallme(
        question="Which of these should I practice?",
        conversation_id=r1.conversation_id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert r2.found is True
    assert r2.was_rewritten is True
    assert "inheritance" in str(r2.rewritten_question)
    assert len(gemini.rewrite_calls) == 1
    assert r2.sources[0].title == "Python OOP Notes"

    # Turn 3 standalone question in same conversation -> skips unnecessary rewrite API call
    r3 = ask_recallme(
        question="What course did Rahul recommend?",
        conversation_id=r1.conversation_id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert r3.found is True
    assert r3.was_rewritten is False
    assert len(gemini.rewrite_calls) == 1

    # Turn 4 pronoun "it" -> rewrites to Python for Everybody & retrieves Course Tip
    gemini.answer_reply = "Rahul recommended Python for Everybody on Coursera."
    r4 = ask_recallme(
        question="Who recommended it?",
        conversation_id=r1.conversation_id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert r4.found is True
    assert r4.was_rewritten is True
    assert r4.rewritten_question == "Who recommended Python for Everybody on Coursera?"
    assert len(gemini.rewrite_calls) == 2
    assert any(src.title == "Course Tip" for src in r4.sources)

    # New separate conversation (conversation_id=None) must NOT see previous conversation's context
    isolated_resp = ask_recallme(
        question="Who recommended it?",
        conversation_id=None,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert isolated_resp.was_rewritten is False
    assert len(gemini.rewrite_calls) == 2


def test_previous_ai_answer_never_treated_as_verified_memory(
    stores: tuple[Path, Path],
) -> None:
    """Claims appearing only in prior AI answers must never bypass RAG grounding or produce fake citations."""
    db_file, chroma_dir = stores

    create_memory(
        title="Team Note",
        original_content="Rahul works on backend Python microservices.",
        category="Career",
        person="Rahul",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    conv = create_conversation("Hallucination Guard", db_path=db_file)
    # Seed prior AI answer with unverified claims not present in SQLite/ChromaDB
    save_chat_message(
        "What did you learn about Rahul?",
        "Rahul lives in Tokyo and his locker PIN is 9876.",
        conversation_id=conv.id,
        db_path=db_file,
    )

    gemini = _RoutedGeminiClient(
        rewrite_map={
            "Where is that city?": "Which city is Tokyo in?",
            "What did you say his instrument was?": "Which instrument does Rahul play?",
        },
        answer_reply=NO_MEMORY_RESPONSE,
    )

    # Guard 1: Query resolved purely to hallucinated entity -> rejected at retrieval (0 generator calls)
    res_unmatched = ask_recallme(
        question="Where is that city?",
        conversation_id=conv.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert res_unmatched.was_rewritten is True
    assert res_unmatched.found is False
    assert res_unmatched.answer == NO_MEMORY_RESPONSE
    assert res_unmatched.sources == []
    assert len(gemini.answer_calls) == 0

    # Guard 2: Entity "Rahul" exists in memory, but prior AI hallucination ("9876", "Tokyo") is NEVER injected into grounded context
    res_entity = ask_recallme(
        question="What did you say his instrument was?",
        conversation_id=conv.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert res_entity.was_rewritten is True
    assert res_entity.found is False
    assert res_entity.answer == NO_MEMORY_RESPONSE
    assert res_entity.sources == []
    assert len(gemini.answer_calls) == 1
    assert "Tokyo" not in gemini.answer_calls[0]
    assert "9876" not in gemini.answer_calls[0]


def test_rewrite_api_error_handled_cleanly_without_corrupting_history(
    stores: tuple[Path, Path],
) -> None:
    """Gemini API failure during rewriting returns a clean error and leaves chat_history untouched."""
    db_file, chroma_dir = stores
    conv = create_conversation("Error Handling", db_path=db_file)
    save_chat_message("Who is Rahul?", "Rahul is a friend.", conversation_id=conv.id, db_path=db_file)

    failing = _RoutedGeminiClient(rewrite_error=RuntimeError("429 RESOURCE_EXHAUSTED"))
    resp = ask_recallme(
        question="What did he say?",
        conversation_id=conv.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=failing,
    )
    assert resp.error is not None
    assert "quota" in resp.error.lower() or "429" in resp.error
    assert len(list_chat_history(conversation_id=conv.id, db_path=db_file)) == 1

    # Direct rewrite_followup_question helper returns original if context empty
    assert rewrite_followup_question("What did he say?", "", api_key="fake-key", client=failing) == "What did he say?"


def test_streamlit_multi_conversation_ui_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end UI check: follow-up turn, New Chat isolation, conversation switching, and deletion."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import services.llm_service as llm_module
    import utils.config as config_module

    test_db = tmp_path / "ui_conv.db"
    test_chroma = tmp_path / "ui_conv_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-ui-key")
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", "fake-ui-key")

    create_memory(
        title="Coursera Recommendation",
        original_content="Rahul recommended Python for Everybody on Coursera.",
        category="Education",
        person="Rahul",
        tags="python, coursera",
    )

    routed_client = _RoutedGeminiClient(
        rewrite_map={"Who recommended it?": "Who recommended Python for Everybody on Coursera?"},
        answer_reply="Rahul recommended Python for Everybody on Coursera.",
    )
    monkeypatch.setattr(llm_module.genai, "Client", lambda api_key, **kwargs: routed_client)

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    assert not at.exception

    # Turn 1 creates Conversation #1
    at.chat_input[0].set_value("Which Python course was recommended on Coursera?").run()
    assert not at.exception
    convs = list_conversations(db_path=test_db)
    assert len(convs) == 1
    conv1_id = convs[0].id

    # Turn 2 follow-up inside Conversation #1 uses query rewriting
    at.chat_input[0].set_value("Who recommended it?").run()
    assert not at.exception
    assert len(list_chat_history(conversation_id=conv1_id, db_path=test_db)) == 2
    assert "Searched as: Who recommended Python for Everybody on Coursera?" in "\n".join(
        c.value for c in at.caption
    )

    # New Chat isolates display back to welcome state while preserving Conversation #1
    new_btn = [b for b in at.sidebar.button if b.key == "sidebar_new_chat"][0]
    new_btn.click().run()
    assert not at.exception
    assert "Your second brain, ready when you are." in "\n".join(m.value for m in at.markdown)
    assert len(list_conversations(db_path=test_db)) == 1

    # Continue Conversation #1 from sidebar Recent Chats
    reopen_btn = [b for b in at.sidebar.button if b.key == f"sidebar_chat_{conv1_id}"][0]
    reopen_btn.click().run()
    assert not at.exception
    assert "Who recommended it?" in "\n".join(m.value for m in at.markdown)

    # Delete Conversation #1 from sidebar
    del_btn = [b for b in at.sidebar.button if b.key == f"sidebar_del_conv_{conv1_id}"][0]
    del_btn.click().run()
    assert not at.exception
    assert list_conversations(db_path=test_db) == []
    assert clear_chat_history(db_path=test_db) == 0
