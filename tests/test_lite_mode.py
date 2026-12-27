"""Tests for RecallMe AI <=512 MB Lightweight Render Mode (Gemini Embeddings + SQLite vectors)."""

from __future__ import annotations

import builtins
import math
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.server import create_app
from database.db import init_db
from services.audio_service import get_whisper_model
from services.duplicate_service import check_duplicate_memory
from services.embedding_service import (
    delete_memory_embeddings,
    get_active_embedding_backend,
    get_indexed_memory_ids,
    get_vector_store_stats,
    index_memory,
    rebuild_vector_index,
    semantic_search,
)
from services.memory_service import create_memory, delete_memory, get_memory_by_id, update_memory
from services.reranker_service import rerank_candidates_with_meta
from services.search_service import hybrid_search


def _fake_embed_vector(text: str, dim: int = 16) -> list[float]:
    """Deterministic keyword-seeded embedding vector for unit tests (no network)."""
    lowered = text.lower()
    vec = [0.01] * dim
    if "python" in lowered or "fastapi" in lowered:
        vec[0] += 3.0
    if "pasta" in lowered or "recipe" in lowered or "garlic" in lowered:
        vec[1] += 3.0
    if "rahul" in lowered or "course" in lowered:
        vec[2] += 3.0
    if "render" in lowered or "deploy" in lowered:
        vec[3] += 3.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


class _FakeEmbedModels:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls: list[list[str]] = []

    def embed_content(self, *, model, contents, config=None):
        if self.fail:
            raise RuntimeError("Simulated Gemini embedding failure")
        items = list(contents) if isinstance(contents, list) else [str(contents)]
        self.calls.append(items)
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=_fake_embed_vector(text)) for text in items
            ]
        )


class _FakeGeminiClient:
    def __init__(self, fail: bool = False):
        self.models = _FakeEmbedModels(fail=fail)


def test_embedding_backend_selection(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    assert get_active_embedding_backend() == "gemini"

    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    assert get_active_embedding_backend() == "local"

    monkeypatch.setenv("EMBEDDING_PROVIDER", "auto")
    monkeypatch.setenv("RECALLME_LITE_MODE", "true")
    assert get_active_embedding_backend() == "gemini"

    monkeypatch.setenv("RECALLME_LITE_MODE", "false")
    assert get_active_embedding_backend() == "local"


def test_sqlite_gemini_vectors_crud_and_search(tmp_path, monkeypatch):
    db_path = tmp_path / "lite.db"
    init_db(db_path)

    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    fake_client = _FakeGeminiClient()

    m1 = create_memory(
        title="FastAPI Learning",
        original_content="Built a REST API in Python with FastAPI",
        category="Career",
        db_path=db_path,
        sync_vector=False,
        auto_enrich=False,
        discover_connections=False,
        extract_timeline=False,
    )
    m2 = create_memory(
        title="Dinner Idea",
        original_content="Cook creamy garlic pasta tonight",
        category="Daily Tasks",
        db_path=db_path,
        sync_vector=False,
        auto_enrich=False,
        discover_connections=False,
        extract_timeline=False,
    )

    chunks1 = index_memory(m1, db_path=db_path, embedding_client=fake_client)
    chunks2 = index_memory(m2, db_path=db_path, embedding_client=fake_client)
    assert chunks1 == 1 and chunks2 == 1
    assert get_indexed_memory_ids(db_path=db_path) == {m1.id, m2.id}

    stats = get_vector_store_stats(db_path=db_path)
    assert stats["embedding_backend"] == "gemini"
    assert stats["indexed_memories"] == 2
    assert stats["chunk_count"] == 2

    hits = semantic_search(
        "Python backend with FastAPI",
        top_k=2,
        db_path=db_path,
        embedding_client=fake_client,
    )
    assert hits and hits[0]["memory_id"] == m1.id
    assert hits[0]["score"] > hits[1]["score"]

    # Update & delete vector cascade
    update_memory(
        memory_id=m2.id,
        title="Deploy Plan",
        original_content="Deploy RecallMe AI backend on Render",
        category="Career",
        tags=["render"],
        db_path=db_path,
        sync_vector=False,
        discover_connections=False,
        extract_timeline=False,
    )
    refreshed = get_memory_by_id(m2.id, db_path=db_path)
    assert refreshed is not None
    assert rebuild_vector_index([m1, refreshed], db_path=db_path, embedding_client=fake_client) == 2

    delete_memory_embeddings(m1.id, db_path=db_path)
    assert get_indexed_memory_ids(db_path=db_path) == {m2.id}
    assert delete_memory(m2.id, db_path=db_path, sync_vector=True) is True
    assert get_indexed_memory_ids(db_path=db_path) == set()


def test_hybrid_search_degrades_gracefully_when_gemini_embeddings_fail(tmp_path, monkeypatch):
    db_path = tmp_path / "hybrid_fallback.db"
    init_db(db_path)

    m1 = create_memory(
        title="Render Deployment Checklist",
        original_content="Use requirements-api-lite.txt so RAM stays below 512 MB on Render.",
        category="Career",
        db_path=db_path,
        sync_vector=False,
        auto_enrich=False,
        discover_connections=False,
        extract_timeline=False,
    )

    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setattr("services.embedding_service._resolve_gemini_embed_key", lambda api_key=None: (_ for _ in ()).throw(RuntimeError("No API key")))

    results = hybrid_search(
        "Render 512 MB requirements",
        top_k=3,
        mode="hybrid",
        rerank=False,
        db_path=db_path,
    )
    assert len(results) == 1
    assert results[0]["memory"].id == m1.id
    assert "keyword" in results[0]["retrieval_sources"]


def test_lite_mode_skips_cross_encoder_and_handles_missing_whisper(tmp_path, monkeypatch):
    db_path = tmp_path / "lite_rerank.db"
    init_db(db_path)
    m1 = create_memory(
        title="Rahul Note",
        original_content="Rahul recommended Python for Everybody",
        category="Education",
        db_path=db_path,
        sync_vector=False,
        auto_enrich=False,
        discover_connections=False,
        extract_timeline=False,
    )
    monkeypatch.setattr("utils.config.RECALLME_LITE_MODE", True)
    kept, meta = rerank_candidates_with_meta(
        "Rahul Python course",
        [{"memory": m1, "rrf_score": 0.5, "retrieval_sources": ["keyword"]}],
        reranker_model=None,
    )
    assert len(kept) == 1
    assert meta["fallback_used"] is True
    assert kept[0]["reranked"] is False

    # Missing whisper package gives actionable error
    get_whisper_model.cache_clear()
    real_import = builtins.__import__

    def _mock_import(name, *args, **kwargs):
        if name == "whisper":
            raise ImportError("No module named 'whisper'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _mock_import)
    with pytest.raises(RuntimeError, match="lightweight cloud mode"):
        get_whisper_model("base")


def test_duplicate_exact_check_works_in_lite_mode_without_numpy(tmp_path, monkeypatch):
    db_path = tmp_path / "lite_dup.db"
    init_db(db_path)
    m1 = create_memory(
        title="Project Goal",
        original_content="Build RecallMe AI Neural Space frontend and deploy it cleanly",
        category="Career",
        db_path=db_path,
        sync_vector=False,
        auto_enrich=False,
        discover_connections=False,
        extract_timeline=False,
    )
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setattr("services.embedding_service._resolve_gemini_embed_key", lambda api_key=None: (_ for _ in ()).throw(RuntimeError("No key")))

    res = check_duplicate_memory(
        title="Project Goal",
        content="Build RecallMe AI Neural Space frontend and deploy it cleanly",
        category="Career",
        rerank=False,
        db_path=db_path,
    )
    assert res["has_duplicates"] is True
    assert res["level"] == "high"
    assert res["candidates"][0]["memory"].id == m1.id


def test_api_health_and_settings_report_gemini_backend(tmp_path, monkeypatch):
    db_path = tmp_path / "api_lite.db"
    init_db(db_path)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    app = create_app(db_path=db_path, chroma_dir=tmp_path / "chroma", uploads_dir=tmp_path / "uploads")
    client = TestClient(app)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["embedding_backend"] == "gemini"

    root = client.get("/")
    assert root.status_code == 200
    assert "RecallMe AI" in root.text

    settings = client.get("/api/v1/settings")
    assert settings.status_code == 200
    assert settings.json()["embedding_backend"] == "gemini"
