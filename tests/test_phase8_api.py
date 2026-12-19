"""FastAPI REST API integration tests verifying Phase 1-8 intelligence reuse."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
import wave

from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter
import pytest

from api.server import create_app
from database.db import init_db
from services.connection_service import create_or_update_relationship
from services.rag_service import NO_MEMORY_RESPONSE
from services.timeline_service import create_timeline_event


class _FakeAPIGeminiClient:
    def __init__(self, reply_text: str | None = None, replies: list[str] | None = None) -> None:
        self.reply_text = reply_text
        self.replies = list(replies) if replies is not None else None
        self.calls: list[dict[str, object]] = []
        self.models = self

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.replies:
            return SimpleNamespace(text=self.replies.pop(0))
        return SimpleNamespace(text=self.reply_text)


def _make_wav_bytes(duration_sec: float = 0.6, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_sec * sample_rate))
    return buf.getvalue()


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (120, 60), color=(20, 25, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "api_test.db"
    chroma_dir = tmp_path / "api_chroma"
    uploads_dir = tmp_path / "api_uploads"
    init_db(db_file)

    fake_llm = _FakeAPIGeminiClient(
        reply_text="You learned Python from Rahul's recommendation and built TaskFlow."
    )
    app = create_app(
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
        llm_client=fake_llm,
    )
    # Prevent auto-enrichment from burning fake_llm responses unless explicitly asserted
    monkeypatch.setattr(
        "services.memory_service.enrich_memory_content",
        lambda **kwargs: {
            "summary": "Mocked concise summary.",
            "tags": ["python", "learning", "project"],
            "entities": {"people": ["Rahul"], "technologies": ["Python"], "projects": ["TaskFlow"]},
            "enriched": True,
        },
    )
    with TestClient(app) as client:
        yield client, db_file, uploads_dir, fake_llm


def test_api_health_dashboard_memories_duplicates_and_merge(api_client) -> None:
    client, db_file, _, _ = api_client

    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/dashboard").json()["stats"]["total_memories"] == 0

    # 1. Create text memory
    r1 = client.post(
        "/api/v1/memories/text",
        json={
            "title": "Rahul Python Recommendation",
            "content": "Rahul recommended Python for Everybody in March 2025.",
            "category": "Education",
            "person": "Rahul",
            "tags": "python, course",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["status"] == "saved"
    m1 = r1.json()["memory"]

    # 2. Exact duplicate detection triggers duplicate_review (does not silently overwrite)
    r_dup = client.post(
        "/api/v1/memories/text",
        json={
            "title": "Rahul Python Recommendation",
            "content": "Rahul recommended Python for Everybody in March 2025.",
            "category": "Education",
        },
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["status"] == "duplicate_review"
    assert r_dup.json()["duplicate"]["has_duplicates"] is True

    # 3. Merge into m1 preserves id
    r_merge = client.post(
        "/api/v1/memories/merge",
        json={
            "target_memory_id": m1["id"],
            "new_title": "Rahul Extra Note",
            "new_content": "Started TaskFlow backend after finishing Python for Everybody.",
            "new_person": "Rahul",
        },
    )
    assert r_merge.status_code == 200
    assert r_merge.json()["status"] == "merged"
    assert r_merge.json()["memory"]["id"] == m1["id"]

    # 4. Detail, edit, search, and library endpoints
    detail = client.get(f"/api/v1/memories/{m1['id']}").json()
    assert len(detail["merge_history"]) == 1

    upd = client.put(
        f"/api/v1/memories/{m1['id']}",
        json={
            "title": "Rahul Python Course & TaskFlow",
            "original_content": "Rahul recommended Python for Everybody in March 2025. Built TaskFlow.",
            "category": "Education",
            "person": "Rahul",
            "tags": "python, course, fastapi",
        },
    )
    assert upd.status_code == 200
    assert upd.json()["memory"]["title"] == "Rahul Python Course & TaskFlow"

    search_res = client.get("/api/v1/memories/search", params={"query": "Python Rahul"}).json()
    assert len(search_res["results"]) >= 1

    # 5. Settings never exposes raw GEMINI_API_KEY
    settings_json = client.get("/api/v1/settings").json()
    assert "api_key" not in json.dumps(settings_json).lower()
    assert "gemini_configured" in settings_json


def test_api_ask_citations_fallback_graph_timeline_and_insights(api_client) -> None:
    client, db_file, _, fake_llm = api_client

    m1 = client.post(
        "/api/v1/memories/text",
        json={
            "title": "Python Study",
            "content": "Rahul recommended Python for Everybody in March 2025.",
            "category": "Education",
            "person": "Rahul",
            "force_save": True,
        },
    ).json()["memory"]
    m2 = client.post(
        "/api/v1/memories/text",
        json={
            "title": "TaskFlow Build",
            "content": "Built TaskFlow using Python.",
            "category": "Career",
            "force_save": True,
        },
    ).json()["memory"]

    create_or_update_relationship(
        source_memory_id=m2["id"],
        target_memory_id=m1["id"],
        relationship_type="Learned from",
        explanation="TaskFlow used Python learned from Rahul's recommendation.",
        confidence=0.88,
        db_path=db_file,
    )
    ev = create_timeline_event(
        memory_id=m1["id"],
        event_title="Course recommendation from Rahul",
        event_description="Recommended Python for Everybody.",
        event_date="2025-03",
        date_precision="month",
        event_category="Recommendation",
        entities=["Rahul", "Python"],
        is_manual=True,
        db_path=db_file,
    )

    # Graph + Node Inspector
    graph = client.get("/api/v1/graph").json()
    assert graph["stats"]["total_nodes"] >= 4
    assert graph["stats"]["total_edges"] >= 3
    node_det = client.get("/api/v1/graph/node/ent:technology:python").json()
    assert len(node_det["source_memories"]) >= 2

    # Timeline list + manual edit/delete
    tl = client.get("/api/v1/timeline", params={"year": "2025"}).json()
    assert len(tl["events"]) == 1
    assert tl["events"][0]["event"]["id"] == ev.id

    # Insights reflect actual saved records
    insights = client.get("/api/v1/insights").json()
    assert insights["total_relationships"] == 1
    assert insights["top_technologies"][0]["name"] == "Python"

    # Ask RecallMe returns grounded answer, evidence, sources, and followups
    ask_res = client.post(
        "/api/v1/chat/ask",
        json={"question": "Which project did I build using Python?"},
    ).json()
    assert ask_res["found"] is True
    assert ask_res["sources"]
    assert ask_res["evidence"]["evidence_level"] in {"High", "Moderate", "Partial"}

    # Conversation isolation & exact no-memory fallback
    miss = client.post(
        "/api/v1/chat/ask",
        json={"question": "What submarine did I pilot in 1999?"},
    ).json()
    assert miss["found"] is False
    assert miss["answer"] == NO_MEMORY_RESPONSE
    assert miss["sources"] == []

    # Delete memory cleans up timeline & relationships
    del_res = client.delete(f"/api/v1/memories/{m1['id']}")
    assert del_res.status_code == 200
    assert client.get("/api/v1/timeline").json()["events"] == []


def test_api_multimodal_capture_staging_cleanup_and_voice(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, uploads_dir, _ = api_client

    monkeypatch.setattr(
        "api.server.transcribe_audio_bytes",
        lambda fname, raw: {
            "transcript": "Voice memo about FastAPI migration.",
            "language": "en",
            "suggested_title": "FastAPI Voice Note",
            "suggested_summary": "Voice memo about FastAPI migration.",
            "suggested_category": "Career",
        },
    )
    monkeypatch.setattr(
        "api.server.extract_text_from_image_bytes",
        lambda fname, raw: {
            "extracted_text": "Architecture diagram notes.",
            "has_text": True,
            "dimensions": (120, 60),
            "suggested_title": "Diagram OCR",
            "suggested_summary": "Architecture diagram notes.",
            "suggested_category": "Ideas",
        },
    )
    monkeypatch.setattr(
        "api.server.extract_text_from_pdf_bytes",
        lambda fname, raw: {
            "extracted_text": "[Page 1]\nDesign specification notes.",
            "page_count": 1,
            "pages_with_text": 1,
            "is_scanned": False,
            "warning": "",
            "suggested_title": "Design Spec PDF",
            "suggested_summary": "Design specification notes.",
            "suggested_category": "Career",
        },
    )
    monkeypatch.setattr(
        "api.server.transcribe_voice_recording",
        lambda filename, file_bytes: {
            "transcript": "What did I save about Python?",
            "duration_seconds": 0.6,
            "language": "en",
        },
    )
    monkeypatch.setattr(
        "api.server.synthesize_speech_bytes",
        lambda text: _make_wav_bytes(0.4),
    )

    # Audio extract + save
    a_tx = client.post(
        "/api/v1/capture/audio/transcribe",
        files={"file": ("note.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert a_tx.status_code == 200
    staged_audio_id = a_tx.json()["staged_id"]
    a_save = client.post(
        "/api/v1/capture/save-multimodal",
        json={
            "source_type": "audio",
            "staged_id": staged_audio_id,
            "title": "FastAPI Voice Note",
            "extracted_text": "Voice memo about FastAPI migration.",
            "category": "Career",
            "force_save": True,
        },
    )
    assert a_save.status_code == 200
    assert a_save.json()["memory"]["source_type"] == "audio"

    # Image OCR + discard cleans staged file cleanly
    img_ocr = client.post(
        "/api/v1/capture/image/ocr",
        files={"file": ("arch.png", _make_png_bytes(), "image/png")},
    )
    assert img_ocr.status_code == 200
    staged_img_id = img_ocr.json()["staged_id"]
    assert client.delete(f"/api/v1/capture/staged/{staged_img_id}").json()["cleaned"] is True

    # PDF extract + save
    pdf_ext = client.post(
        "/api/v1/capture/pdf/extract",
        files={"file": ("spec.pdf", _make_pdf_bytes(), "application/pdf")},
    )
    assert pdf_ext.status_code == 200
    pdf_save = client.post(
        "/api/v1/capture/save-multimodal",
        json={
            "source_type": "pdf",
            "staged_id": pdf_ext.json()["staged_id"],
            "title": "Design Spec PDF",
            "extracted_text": "Design specification notes.",
            "category": "Career",
            "force_save": True,
        },
    )
    assert pdf_save.status_code == 200
    assert pdf_save.json()["memory"]["source_type"] == "pdf"

    # Voice chat transcribe + offline TTS return valid audio/wav
    v_tx = client.post(
        "/api/v1/chat/voice/transcribe",
        files={"file": ("q.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert v_tx.status_code == 200
    assert v_tx.json()["transcript"] == "What did I save about Python?"

    v_tts = client.post("/api/v1/chat/voice/tts", json={"text": "Hello from RecallMe AI"})
    assert v_tts.status_code == 200
    assert v_tts.headers["content-type"] == "audio/wav"
    assert v_tts.content[:4] == b"RIFF"
