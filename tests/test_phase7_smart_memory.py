"""Phase 7 Update 1 tests: Smart Memory Understanding (Summaries, Auto-Tags, Entities)."""

from __future__ import annotations

import json
from pathlib import Path
import socket
from types import SimpleNamespace
import pytest

from database.db import get_connection, init_db
from services.memory_service import (
    backfill_smart_metadata,
    create_memory,
    delete_memory,
    get_memory_by_id,
    list_all_tags,
    list_memories,
    update_memory,
)
from services.rag_service import NO_MEMORY_RESPONSE, ask_recallme
from services.search_service import hybrid_search, keyword_search
from services.smart_memory_service import (
    enrich_memory_content,
    parse_and_validate_enrichment_json,
    validate_entities_dict,
)


class _FakeSmartGeminiClient:
    """Mocked Gemini client for deterministic smart-memory and RAG tests."""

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
    db_file = tmp_path / "p7_smart.db"
    chroma_dir = tmp_path / "p7_chroma"
    init_db(db_file)
    return db_file, chroma_dir


def test_smart_summary_and_empty_content_guard(stores: tuple[Path, Path]) -> None:
    """New memories get concise AI summaries while empty text makes zero LLM calls."""
    db_file, chroma_dir = stores

    # Empty content guard
    spy_client = _FakeSmartGeminiClient(reply_text="{}")
    empty_res = enrich_memory_content("Title", "   ", client=spy_client)
    assert empty_res["enriched"] is False
    assert len(spy_client.calls) == 0

    payload = {
        "summary": "Rahul suggested completing the Python for Everybody course on Coursera by May 20.",
        "tags": ["python", "coursera", "education", "programming"],
        "entities": {
            "people": ["Rahul"],
            "organizations": ["Coursera"],
            "places": [],
            "technologies": ["Python"],
            "courses": ["Python for Everybody"],
            "projects": [],
            "dates": ["May 20"],
        },
    }
    client = _FakeSmartGeminiClient(reply_text=json.dumps(payload))

    mem = create_memory(
        title="Course Tip",
        original_content=(
            "Had coffee with Rahul today and he recommended finishing "
            "Python for Everybody on Coursera before May 20."
        ),
        category="Education",
        auto_enrich=True,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=client,
    )

    assert len(client.calls) == 1
    assert mem.summary == payload["summary"]
    assert "Had coffee with Rahul today" in mem.original_content
    assert mem.entities["courses"] == ["Python for Everybody"]
    assert mem.entities["dates"] == ["May 20"]


def test_auto_tag_generation_normalization_and_manual_preservation(
    stores: tuple[Path, Path],
) -> None:
    """Auto tags normalize to 3-5 unique lowercase items without overwriting manual tags."""
    db_file, chroma_dir = stores

    # Seed an existing tag vocabulary item
    create_memory(
        title="Seed Note",
        original_content="Existing Python note.",
        category="Education",
        tags="python, learning",
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    client = _FakeSmartGeminiClient(
        reply_text=json.dumps(
            {
                "summary": "Building a FastAPI microservice in Docker.",
                "tags": ["Python", "python", "FastAPI ", "docker", "backend", "api", "extra-ignored"],
                "entities": {"technologies": ["FastAPI", "Docker", "Python"]},
            }
        )
    )

    # 1. No manual tags -> uses normalized, deduplicated auto tags (capped at 5)
    auto_mem = create_memory(
        title="API Stack",
        original_content="Build the new microservice with FastAPI and Docker.",
        category="Career",
        tags="",
        auto_enrich=True,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=client,
    )
    assert auto_mem.tags == ["api", "backend", "docker", "fastapi", "python"]
    assert len(auto_mem.tags) == 5
    prompt_sent = str(client.calls[0]["contents"])
    assert "learning" in prompt_sent and "python" in prompt_sent

    # 2. User can edit or remove auto-generated tags while preserving entities
    edited = update_memory(
        memory_id=auto_mem.id,
        title=auto_mem.title,
        original_content=auto_mem.original_content,
        category=auto_mem.category,
        tags="fastapi, custom-tag",
        summary=auto_mem.summary,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert edited is not None
    assert edited.tags == ["custom-tag", "fastapi"]
    assert edited.entities["technologies"] == ["Docker", "FastAPI", "Python"]

    # 3. Manually supplied tags are NEVER overwritten when saving
    manual_mem = create_memory(
        title="Manual Tag Guard",
        original_content="Deploy FastAPI service with Docker Compose.",
        category="Career",
        tags="my-tag, priority",
        auto_enrich=True,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=client,
    )
    assert manual_mem.tags == ["my-tag", "priority"]


def test_structured_entity_extraction_and_cascade_delete(stores: tuple[Path, Path]) -> None:
    """Structured entities validate cleanly, persist in SQLite, and cascade on memory deletion."""
    db_file, chroma_dir = stores

    validated = validate_entities_dict(
        {
            "person": ["Dr. Ananya Nair", "dr. ananya nair"],
            "company": ["SmileCare Clinic"],
            "location": ["Bengaluru"],
            "tech": ["SQLite"],
            "course": ["CS50"],
            "project": ["RecallMe AI"],
            "important_dates": ["Nov 15, 2026"],
            "unknown_junk": ["should be ignored"],
            "technologies": [123, "", "   "],  # type: ignore[list-item]
        }
    )
    assert validated == {
        "people": ["Dr. Ananya Nair"],
        "organizations": ["SmileCare Clinic"],
        "places": ["Bengaluru"],
        "technologies": ["SQLite"],
        "courses": ["CS50"],
        "projects": ["RecallMe AI"],
        "dates": ["Nov 15, 2026"],
    }

    mem = create_memory(
        title="Dental Checkup",
        original_content="Visit Dr. Ananya Nair at SmileCare Clinic in Bengaluru on Nov 15, 2026.",
        category="Health and Fitness",
        entities=validated,
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    fetched = get_memory_by_id(mem.id, db_path=db_file)
    assert fetched is not None
    assert fetched.entities["organizations"] == ["SmileCare Clinic"]
    assert fetched.entities["places"] == ["Bengaluru"]

    assert delete_memory(mem.id, db_path=db_file, chroma_dir=chroma_dir) is True
    with get_connection(db_file) as conn:
        remaining = conn.execute(
            "SELECT COUNT(*) FROM memory_entities WHERE memory_id = ?",
            (mem.id,),
        ).fetchone()[0]
    assert remaining == 0


def test_malformed_json_and_gemini_api_failures_never_block_creation(
    stores: tuple[Path, Path],
) -> None:
    """Malformed JSON or Gemini API outages must fall back safely without blocking saves."""
    db_file, chroma_dir = stores

    malformed = parse_and_validate_enrichment_json("Not valid JSON at all {{{")
    assert malformed["valid"] is False
    assert malformed["entities"] == {}

    fenced_partial = parse_and_validate_enrichment_json(
        '```json\n{"summary": "Concise note.", "tags": ["a", "b", "c"], "entities": "bad-type"}\n```'
    )
    assert fenced_partial["valid"] is True
    assert fenced_partial["summary"] == "Concise note."
    assert fenced_partial["tags"] == ["a", "b", "c"]
    assert fenced_partial["entities"] == {}

    # Malformed response from mocked Gemini during create_memory -> saves safely
    bad_json_client = _FakeSmartGeminiClient(reply_text="Sorry, I cannot output JSON today.")
    m1 = create_memory(
        title="Fallback Summary Test",
        original_content="Remember to renew passport before August 2027.",
        category="Important Information",
        auto_enrich=True,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=bad_json_client,
    )
    assert "passport" in m1.summary.lower()
    assert m1.entities == {}

    # API quota / DNS failures during create_memory -> saves cleanly with fallback
    for err in (
        RuntimeError("429 RESOURCE_EXHAUSTED"),
        socket.gaierror(8, "nodename nor servname provided, or not known"),
    ):
        failing_client = _FakeSmartGeminiClient(error=err)
        saved = create_memory(
            title="Offline Safe Note",
            original_content="Install PostgreSQL 16 via Homebrew on macOS.",
            category="Education",
            auto_enrich=True,
            db_path=db_file,
            chroma_dir=chroma_dir,
            llm_client=failing_client,
        )
        assert saved.id > 0
        assert "PostgreSQL 16" in saved.summary


def test_existing_memory_preservation_privacy_and_optional_backfill(
    stores: tuple[Path, Path],
) -> None:
    """Backfill enriches legacy memories safely without touching existing text/manual tags or leaking DB."""
    db_file, chroma_dir = stores

    # Existing legacy memory with manual tag & another unrelated secret memory
    legacy_mem = create_memory(
        title="Cloud Architecture Plan",
        original_content="Migrate RecallMe backend containers to Google Cloud Run in Q3 2026.",
        category="Career",
        tags="cloud-migration",
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    secret_mem = create_memory(
        title="Private Vault PIN",
        original_content="Hardware safe PIN-994422 stored in bank locker.",
        category="Finance",
        tags="vault",
        entities={"places": ["Bank Locker"]},
        summary="Hardware safe PIN stored in bank locker.",
        auto_enrich=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    backfill_client = _FakeSmartGeminiClient(
        reply_text=json.dumps(
            {
                "summary": "Plan to migrate RecallMe backend containers to Google Cloud Run in Q3 2026.",
                "tags": ["cloud", "gcp", "containers"],
                "entities": {
                    "organizations": ["Google"],
                    "technologies": ["Google Cloud Run"],
                    "projects": ["RecallMe"],
                    "dates": ["Q3 2026"],
                },
            }
        )
    )

    stats = backfill_smart_metadata(
        db_path=db_file,
        chroma_dir=chroma_dir,
        overwrite_existing_tags=False,
        llm_client=backfill_client,
    )
    # Only legacy_mem needed enrichment; secret_mem already had summary + tag + entity
    assert stats["updated"] == 1
    assert stats["skipped"] == 1
    assert len(backfill_client.calls) == 1
    # Privacy: enrichment prompt for legacy_mem must NEVER contain secret_mem's text
    assert "PIN-994422" not in str(backfill_client.calls[0]["contents"])

    refreshed = get_memory_by_id(legacy_mem.id, db_path=db_file)
    assert refreshed is not None
    # Manual tag preserved, original content preserved, AI summary + entities added
    assert refreshed.tags == ["cloud-migration"]
    assert refreshed.original_content == legacy_mem.original_content
    assert "Google Cloud Run" in refreshed.entities["technologies"]
    # Unenriched secret memory completely untouched
    assert get_memory_by_id(secret_mem.id, db_path=db_file).original_content == secret_mem.original_content  # type: ignore[union-attr]


def test_search_and_rag_with_summaries_tags_entities_and_fallback(
    stores: tuple[Path, Path],
) -> None:
    """Search, hybrid retrieval, and RAG retrieve via AI summary, auto-tags, and entities, preserving fallback."""
    db_file, chroma_dir = stores

    enrich_client = _FakeSmartGeminiClient(
        reply_text=json.dumps(
            {
                "summary": "Orchestration workshop covering Kubernetes cluster autoscaling at KubeCon.",
                "tags": ["kubernetes", "devops", "workshop", "containers"],
                "entities": {
                    "organizations": ["CNCF"],
                    "places": ["Salt Lake City"],
                    "technologies": ["Kubernetes", "Helm"],
                    "dates": ["November 12"],
                },
            }
        )
    )
    mem = create_memory(
        title="November Workshop Note",
        original_content="Attend the CNCF container orchestration session in Salt Lake City on November 12 using Helm.",
        category="Career",
        auto_enrich=True,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=enrich_client,
    )

    # Search by extracted entity ("CNCF"), auto-generated tag ("devops"), and summary term ("autoscaling")
    assert [m.id for m in list_memories(search_query="CNCF", db_path=db_file)] == [mem.id]
    assert keyword_search("autoscaling", db_path=db_file)[0]["memory_id"] == mem.id
    assert keyword_search("devops", db_path=db_file)[0]["memory_id"] == mem.id
    assert hybrid_search("Salt Lake City CNCF", db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == mem.id

    rag_client = _FakeSmartGeminiClient(
        reply_text="The CNCF workshop covering Kubernetes autoscaling is in Salt Lake City on November 12."
    )
    rag_hit = ask_recallme(
        question="Where is the Kubernetes autoscaling workshop in Salt Lake City?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=rag_client,
    )
    assert rag_hit.found is True
    assert rag_hit.sources[0].memory_id == mem.id
    assert "Extracted Entities" in str(rag_client.calls[0]["contents"])

    # Unrelated question must hit exact no-memory fallback without calling Gemini answer generation
    before_calls = len(rag_client.calls)
    rag_miss = ask_recallme(
        question="What is my scuba diving license number?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=rag_client,
    )
    assert rag_miss.found is False
    assert rag_miss.answer == NO_MEMORY_RESPONSE
    assert len(rag_client.calls) == before_calls


def test_ui_smart_memory_save_details_and_backfill_apptest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Add Memory auto-enriches via mocked Gemini and Settings Backfill + All Memories render cleanly."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import services.llm_service as llm_module
    import utils.config as config_module

    test_db = tmp_path / "ui_p7.db"
    test_chroma = tmp_path / "ui_p7_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-p7-key")
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", "fake-p7-key")

    mock_json = json.dumps(
        {
            "summary": "Notes from CS50 Web course about Django REST APIs with Prof. Brian Yu.",
            "tags": ["django", "cs50", "python", "webdev"],
            "entities": {
                "people": ["Prof. Brian Yu"],
                "courses": ["CS50 Web"],
                "technologies": ["Django"],
            },
        }
    )
    monkeypatch.setattr(
        llm_module.genai,
        "Client",
        lambda api_key, **kwargs: _FakeSmartGeminiClient(reply_text=mock_json),
    )

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    at.sidebar.radio[0].set_value("Add Memory").run()
    at.text_input[0].set_value("Web Course Summary")
    at.text_area[0].set_value("Studied Django REST APIs in CS50 Web with Prof. Brian Yu.")
    save_btn = [b for b in at.button if "Save Memory" in b.label][0]
    save_btn.click().run()
    assert not at.exception

    saved = list_memories(db_path=test_db)[0]
    assert saved.tags == ["cs50", "django", "python", "webdev"]
    assert saved.entities["courses"] == ["CS50 Web"]
    assert "Prof. Brian Yu" in saved.entities["people"]

    # All Memories renders entity chips & tags cleanly
    at.sidebar.radio[0].set_value("All Memories").run()
    assert not at.exception
    rendered_html = "\n".join(m.value for m in at.markdown)
    assert "CS50 Web" in rendered_html
    assert "#django" in rendered_html

    # Settings Smart Backfill runs cleanly
    at.sidebar.radio[0].set_value("Settings").run()
    backfill_btn = [b for b in at.button if "Enrich Existing Memories" in b.label][0]
    backfill_btn.click().run()
    assert not at.exception
    assert any("Smart backfill complete" in s.value for s in at.success)
