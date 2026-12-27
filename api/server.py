"""FastAPI REST API wrapping existing RecallMe AI Phase 1-8 Python services."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date
import os
from pathlib import Path
import tempfile
from typing import Any
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from database.db import init_db
from database.models import (
    ChatMessage,
    Conversation,
    KnowledgeGraphEdge,
    KnowledgeGraphNode,
    Memory,
    MemoryMergeRecord,
    MemoryRelationship,
    TimelineEvent,
)
from services.audio_service import (
    save_audio_memory,
    transcribe_audio_bytes,
    transcribe_voice_recording,
)
from services.connection_service import (
    delete_relationship,
    discover_all_missing_relationships,
    get_related_memories,
    list_all_relationships,
)
from services.document_service import extract_text_from_pdf_bytes, save_pdf_memory
from services.duplicate_service import (
    check_duplicate_memory,
    cleanup_staged_upload,
    get_merge_history,
    merge_memories,
)
from services.embedding_service import (
    get_active_embedding_backend,
    get_vector_store_stats,
    rebuild_vector_index,
)
from services.evidence_service import EvidenceAssessment
from services.insights_service import get_personal_insights
from services.knowledge_graph_service import build_knowledge_graph, get_node_details
from services.llm_service import check_gemini_connection
from services.memory_service import (
    backfill_smart_metadata,
    create_memory,
    delete_memory,
    generate_daily_summary,
    get_memory_activity,
    get_memory_by_id,
    get_memory_stats,
    list_all_tags,
    list_memories,
    update_memory,
)
from services.ocr_service import extract_text_from_image_bytes, save_image_memory
from services.rag_service import (
    RAGResponse,
    SourceReference,
    ask_recallme,
    clear_chat_history,
    create_conversation,
    delete_conversation,
    generate_suggested_questions,
    get_conversation,
    list_chat_history,
    list_conversations,
)
from services.search_service import hybrid_search
from services.timeline_service import (
    backfill_timeline_events,
    create_timeline_event,
    delete_timeline_event,
    format_event_date_label,
    get_timeline_events_for_memory,
    get_timeline_filter_options,
    get_timeline_stats,
    list_timeline_events,
    update_timeline_event,
)
from services.tts_service import TTSError, is_tts_available, synthesize_speech_bytes
from utils import config
from utils.helpers import format_timestamp, suggest_category

_STAGED_ROOT = Path(tempfile.gettempdir()) / "recallme_neural_staged"


def _store_paths(app_obj: FastAPI) -> tuple[Path | None, Path | None, Path | None]:
    """Return optional overridden (db_path, chroma_dir, uploads_dir) for isolated testing."""
    db_path = getattr(app_obj.state, "db_path", None)
    chroma_dir = getattr(app_obj.state, "chroma_dir", None)
    uploads_dir = getattr(app_obj.state, "uploads_dir", None)
    return db_path, chroma_dir, uploads_dir


def _serialize_memory(mem: Memory) -> dict[str, Any]:
    return {
        "id": mem.id,
        "title": mem.title,
        "original_content": mem.original_content,
        "extracted_text": mem.extracted_text,
        "summary": mem.summary,
        "category": mem.category,
        "person": mem.person,
        "source_type": mem.source_type,
        "created_at": mem.created_at,
        "created_display": format_timestamp(mem.created_at),
        "updated_at": mem.updated_at,
        "tags": list(mem.tags),
        "entities": dict(mem.entities),
    }


def _serialize_timeline_event(ev: TimelineEvent) -> dict[str, Any]:
    return {
        "id": ev.id,
        "memory_id": ev.memory_id,
        "event_title": ev.event_title,
        "event_description": ev.event_description,
        "event_date": ev.event_date,
        "date_precision": ev.date_precision,
        "event_date_display": format_event_date_label(ev.event_date, ev.date_precision),
        "event_category": ev.event_category,
        "entities": list(ev.entities),
        "created_at": ev.created_at,
        "updated_at": ev.updated_at,
        "is_manual": ev.is_manual,
    }


def _serialize_relationship(rel: MemoryRelationship) -> dict[str, Any]:
    return asdict(rel)


def _serialize_source(src: SourceReference) -> dict[str, Any]:
    return asdict(src)


def _serialize_evidence(ev: EvidenceAssessment | None) -> dict[str, Any] | None:
    if ev is None:
        return None
    return {
        "evidence_level": ev.evidence_level,
        "direct_memory_ids": list(ev.direct_memory_ids),
        "inferred_links": list(ev.inferred_links),
        "claims": [asdict(c) for c in ev.claims],
        "incomplete_notes": list(ev.incomplete_notes),
        "reasoning_chains": list(ev.reasoning_chains),
        "has_low_confidence_inference": ev.has_low_confidence_inference,
    }


def _serialize_duplicate_result(dup: dict[str, Any]) -> dict[str, Any]:
    def _ser_cand(c: dict[str, Any]) -> dict[str, Any]:
        return {
            "memory": _serialize_memory(c["memory"]),
            "level": c["level"],
            "reason": c["reason"],
            "is_exact_match": bool(c.get("is_exact_match", False)),
            "semantic_score": c.get("semantic_score"),
            "rerank_score": c.get("rerank_score"),
            "rrf_score": c.get("rrf_score"),
            "retrieval_sources": list(c.get("retrieval_sources") or []),
        }

    return {
        "enabled": bool(dup.get("enabled", True)),
        "level": dup.get("level", "low"),
        "has_duplicates": bool(dup.get("has_duplicates", False)),
        "best_match": _ser_cand(dup["best_match"]) if dup.get("best_match") else None,
        "candidates": [_ser_cand(c) for c in dup.get("candidates", [])],
    }


def _stage_file(filename: str, file_bytes: bytes) -> tuple[str, Path]:
    _STAGED_ROOT.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename or "upload.bin").name
    staged_id = f"{uuid.uuid4().hex}__{safe_name}"
    staged_path = _STAGED_ROOT / staged_id
    staged_path.write_bytes(file_bytes)
    return staged_id, staged_path


def _resolve_staged_file(staged_id: str | None) -> tuple[Path | None, str]:
    if not staged_id:
        return None, ""
    safe_id = Path(staged_id).name
    target = (_STAGED_ROOT / safe_id).resolve()
    if not target.is_relative_to(_STAGED_ROOT.resolve()) or not target.is_file():
        return None, ""
    orig_name = safe_id.split("__", 1)[1] if "__" in safe_id else safe_id
    return target, orig_name


class TextMemoryCreateRequest(BaseModel):
    title: str
    content: str
    category: str = "Important Information"
    person: str = ""
    tags: str | list[str] = ""
    summary: str = ""
    force_save: bool = False


class DuplicateCheckRequest(BaseModel):
    title: str = ""
    content: str
    source_type: str = "text"


class MemoryMergeRequest(BaseModel):
    target_memory_id: int
    new_title: str
    new_content: str
    new_extracted_text: str | None = None
    new_person: str = ""
    new_tags: str | list[str] = ""
    new_source_type: str = "text"
    staged_id: str | None = None


class MultimodalSaveRequest(BaseModel):
    source_type: str
    staged_id: str
    title: str
    extracted_text: str
    category: str = "Important Information"
    person: str = ""
    tags: str | list[str] = ""
    summary: str = ""
    page_count: int = 1
    force_save: bool = False


class MemoryUpdateRequest(BaseModel):
    title: str
    original_content: str
    category: str
    person: str = ""
    tags: str | list[str] = ""
    summary: str | None = None
    extracted_text: str | None = None


class SuggestCategoryRequest(BaseModel):
    title: str = ""
    content: str = ""


class ConversationCreateRequest(BaseModel):
    title: str = "New Chat"


class AskRequest(BaseModel):
    question: str
    conversation_id: int | None = None
    top_k: int = Field(default=5, ge=1, le=10)
    min_score: float = Field(default=0.25, ge=0.0, le=1.0)


class TTSRequest(BaseModel):
    text: str


class TimelineEventCreateRequest(BaseModel):
    memory_id: int
    event_title: str
    event_description: str = ""
    event_date: str = ""
    date_precision: str | None = None
    event_category: str = "Event"
    entities: list[str] | str = ""


class TimelineEventUpdateRequest(BaseModel):
    event_title: str
    event_description: str = ""
    event_date: str = ""
    date_precision: str | None = None
    event_category: str = "Event"
    entities: list[str] | str = ""


def create_app(
    *,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    uploads_dir: Path | None = None,
    llm_client: Any | None = None,
) -> FastAPI:
    """Create the FastAPI application with optional isolated storage overrides for testing."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        d_path, _, _ = _store_paths(fastapi_app)
        init_db(d_path)
        yield

    application = FastAPI(
        title="RecallMe AI – Neural Space API",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.db_path = db_path
    application.state.chroma_dir = chroma_dir
    application.state.uploads_dir = uploads_dir
    application.state.llm_client = llm_client

    extra_origins = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "").split(",")
        if o.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:3001",
            "http://localhost:8501",
            *extra_origins,
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def root_status_page() -> str:
        frontend_url = os.getenv("FRONTEND_URL", "https://recallme-neural-space.onrender.com").strip()
        backend = get_active_embedding_backend()
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>RecallMe AI – Neural Space API</title>
  <style>
    body {{ background:#080B12; color:#F4F5FA; font-family:Inter,system-ui,-apple-system,sans-serif; margin:0; display:grid; place-items:center; min-height:100vh; padding:24px; }}
    .card {{ max-width:560px; width:100%; background:#101625; border:1px solid #1E293B; border-radius:16px; padding:28px; box-shadow:0 20px 60px rgba(0,0,0,0.45); }}
    .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; background:rgba(85,214,232,0.14); color:#55D6E8; margin-bottom:14px; }}
    h1 {{ margin:0 0 8px; font-size:24px; font-weight:600; }}
    p {{ color:#9CA3B8; line-height:1.6; margin:0 0 20px; }}
    .links {{ display:flex; flex-wrap:wrap; gap:10px; }}
    a {{ text-decoration:none; padding:10px 14px; border-radius:10px; font-size:14px; font-weight:500; }}
    .primary {{ background:#9B7BFF; color:#080B12; }}
    .secondary {{ background:#151C2C; color:#F4F5FA; border:1px solid #263147; }}
  </style>
</head>
<body>
  <main class="card">
    <span class="badge">API Online • {backend} embeddings</span>
    <h1>RecallMe AI – Neural Space API</h1>
    <p>This service hosts the FastAPI backend for RecallMe AI. Open the Neural Space web interface or inspect API endpoints below.</p>
    <div class="links">
      <a class="primary" href="{frontend_url}">Open Neural Space UI</a>
      <a class="secondary" href="/docs">API Docs</a>
      <a class="secondary" href="/api/v1/health">Health JSON</a>
    </div>
  </main>
</body>
</html>"""

    @application.get("/api/v1/health")
    def health() -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        stats = get_memory_stats(db_path=d_path)
        return {
            "status": "ok",
            "product": config.APP_NAME,
            "total_memories": stats["total_memories"],
            "embedding_backend": get_active_embedding_backend(),
            "lite_mode": config.RECALLME_LITE_MODE,
        }

    @application.get("/api/v1/dashboard")
    def dashboard() -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        stats = get_memory_stats(db_path=d_path)
        activity = get_memory_activity(days=14, db_path=d_path)
        insights = get_personal_insights(limit=6, db_path=d_path)
        graph = build_knowledge_graph(persist_cache=False, db_path=d_path)
        recent = list_memories(limit=6, db_path=d_path)
        timeline_recent = [
            {
                "event": _serialize_timeline_event(row["event"]),
                "memory_id": row["memory"].id,
                "memory_title": row["memory"].title,
                "saved_date_display": row["saved_date_display"],
            }
            for row in insights["timeline_stats"]["recent_events"]
        ]
        return {
            "stats": stats,
            "activity": activity,
            "insights": {
                **{k: v for k, v in insights.items() if k != "timeline_stats"},
                "timeline_stats": {
                    "total_events": insights["timeline_stats"]["total_events"],
                    "dated_events": insights["timeline_stats"]["dated_events"],
                    "unknown_date_events": insights["timeline_stats"]["unknown_date_events"],
                    "events_by_category": insights["timeline_stats"]["events_by_category"],
                    "learning_activity": insights["timeline_stats"]["learning_activity"],
                    "recent_events": timeline_recent,
                },
            },
            "graph_preview": {
                "nodes": [asdict(n) for n in graph["nodes"][:48]],
                "edges": [asdict(e) for e in graph["edges"][:72]],
                "stats": graph["stats"],
            },
            "recent_memories": [_serialize_memory(m) for m in recent],
        }

    @application.get("/api/v1/memories")
    def get_memories(
        search: str | None = None,
        category: str | None = None,
        source_type: str | None = None,
        tag: str | None = None,
        sort_order: str = "newest",
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        s_dt = date.fromisoformat(start_date) if start_date else None
        e_dt = date.fromisoformat(end_date) if end_date else None
        mems = list_memories(
            category=category,
            source_type=source_type,
            search_query=search,
            start_date=s_dt,
            end_date=e_dt,
            limit=limit,
            tag=tag,
            sort_order=sort_order,
            db_path=d_path,
        )
        all_rels = list_all_relationships(db_path=d_path)
        rel_counts: dict[int, int] = {}
        for row in all_rels:
            rel: MemoryRelationship = row["relationship"]
            rel_counts[rel.source_memory_id] = rel_counts.get(rel.source_memory_id, 0) + 1
            rel_counts[rel.target_memory_id] = rel_counts.get(rel.target_memory_id, 0) + 1
        items = []
        for m in mems:
            payload = _serialize_memory(m)
            payload["relationship_count"] = rel_counts.get(m.id, 0)
            items.append(payload)
        return {
            "memories": items,
            "available_tags": list_all_tags(db_path=d_path),
            "categories": list(config.DEFAULT_CATEGORIES),
            "source_types": list(config.SOURCE_TYPES),
        }

    @application.get("/api/v1/memories/search")
    def search_memories_endpoint(
        query: str = Query(..., min_length=1),
        mode: str = "hybrid",
        category: str | None = None,
        source_type: str | None = None,
        top_k: int = Query(default=6, ge=1, le=20),
        min_semantic_score: float = Query(default=0.15, ge=0.0, le=1.0),
    ) -> dict[str, Any]:
        d_path, c_dir, _ = _store_paths(application)
        hits = hybrid_search(
            query=query,
            top_k=top_k,
            category=category,
            source_type=source_type,
            min_semantic_score=min_semantic_score,
            mode=mode,
            db_path=d_path,
            chroma_dir=c_dir,
        )
        return {
            "results": [
                {
                    "memory": _serialize_memory(item["memory"]),
                    "rrf_score": item.get("rrf_score"),
                    "semantic_score": item.get("semantic_score"),
                    "rerank_score": item.get("rerank_score"),
                    "reranked": bool(item.get("reranked", False)),
                    "retrieval_sources": list(item.get("retrieval_sources") or []),
                    "matched_text": str(item.get("matched_text") or ""),
                }
                for item in hits
            ]
        }

    @application.get("/api/v1/memories/{memory_id}")
    def get_memory_detail(memory_id: int) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        mem = get_memory_by_id(memory_id, db_path=d_path)
        if mem is None:
            raise HTTPException(status_code=404, detail=f"Memory #{memory_id} not found.")
        related = get_related_memories(mem.id, db_path=d_path)
        events = get_timeline_events_for_memory(memory_id, db_path=d_path)
        merges: list[MemoryMergeRecord] = get_merge_history(memory_id, db_path=d_path)
        return {
            "memory": _serialize_memory(mem),
            "related": [
                {
                    "relationship": _serialize_relationship(item["relationship"]),
                    "related_memory": _serialize_memory(item["related_memory"]),
                    "relationship_type": item["relationship_type"],
                    "explanation": item["explanation"],
                    "confidence": item["confidence"],
                    "direction": item["direction"],
                }
                for item in related
            ],
            "timeline_events": [_serialize_timeline_event(ev) for ev in events],
            "merge_history": [asdict(m) for m in merges],
        }

    @application.post("/api/v1/memories/check-duplicates")
    def check_duplicates_endpoint(req: DuplicateCheckRequest) -> dict[str, Any]:
        d_path, c_dir, _ = _store_paths(application)
        dup = check_duplicate_memory(
            title=req.title,
            content=req.content,
            db_path=d_path,
            chroma_dir=c_dir,
        )
        return _serialize_duplicate_result(dup)

    @application.post("/api/v1/memories/text")
    def create_text_memory_endpoint(req: TextMemoryCreateRequest) -> dict[str, Any]:
        d_path, c_dir, _ = _store_paths(application)
        llm_client_obj = getattr(application.state, "llm_client", None)
        if not req.content.strip() or not req.title.strip():
            raise HTTPException(status_code=400, detail="Title and memory content cannot be empty.")

        if not req.force_save:
            dup = check_duplicate_memory(
                title=req.title,
                content=req.content,
                db_path=d_path,
                chroma_dir=c_dir,
            )
            if dup.get("has_duplicates"):
                return {
                    "status": "duplicate_review",
                    "duplicate": _serialize_duplicate_result(dup),
                }

        try:
            saved = create_memory(
                title=req.title,
                original_content=req.content,
                category=req.category,
                person=req.person,
                tags=req.tags,
                summary=req.summary or None,
                db_path=d_path,
                chroma_dir=c_dir,
                llm_client=llm_client_obj,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "saved", "memory": _serialize_memory(saved)}

    @application.post("/api/v1/memories/merge")
    def merge_memory_endpoint(req: MemoryMergeRequest) -> dict[str, Any]:
        d_path, c_dir, _ = _store_paths(application)
        llm_client_obj = getattr(application.state, "llm_client", None)
        staged_path, _ = _resolve_staged_file(req.staged_id)
        try:
            result = merge_memories(
                target_memory_id=req.target_memory_id,
                new_title=req.new_title,
                new_content=req.new_content,
                new_extracted_text=req.new_extracted_text,
                new_person=req.new_person,
                new_tags=req.new_tags,
                new_source_type=req.new_source_type,
                staged_upload_path=staged_path,
                db_path=d_path,
                chroma_dir=c_dir,
                llm_client=llm_client_obj,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "status": "merged",
            "memory": _serialize_memory(result["memory"]),
            "merge_record_id": result["merge_record_id"],
            "used_ai_summary": result["used_ai_summary"],
        }

    @application.put("/api/v1/memories/{memory_id}")
    def update_memory_endpoint(memory_id: int, req: MemoryUpdateRequest) -> dict[str, Any]:
        d_path, c_dir, _ = _store_paths(application)
        llm_client_obj = getattr(application.state, "llm_client", None)
        try:
            updated = update_memory(
                memory_id=memory_id,
                title=req.title,
                original_content=req.original_content,
                category=req.category,
                person=req.person,
                tags=req.tags,
                summary=req.summary,
                extracted_text=req.extracted_text,
                db_path=d_path,
                chroma_dir=c_dir,
                llm_client=llm_client_obj,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Memory #{memory_id} not found.")
        return {"memory": _serialize_memory(updated)}

    @application.delete("/api/v1/memories/{memory_id}")
    def delete_memory_endpoint(memory_id: int) -> dict[str, Any]:
        d_path, c_dir, u_dir = _store_paths(application)
        ok = delete_memory(
            memory_id,
            db_path=d_path,
            chroma_dir=c_dir,
            uploads_dir=u_dir,
        )
        if not ok:
            raise HTTPException(status_code=404, detail=f"Memory #{memory_id} not found.")
        return {"deleted": True, "memory_id": memory_id}

    @application.post("/api/v1/capture/suggest-category")
    def suggest_category_endpoint(req: SuggestCategoryRequest) -> dict[str, str]:
        return {"category": suggest_category(req.content, req.title)}

    @application.post("/api/v1/capture/audio/transcribe")
    async def capture_audio_transcribe(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        fname = file.filename or "audio.wav"
        try:
            res = transcribe_audio_bytes(fname, raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        staged_id, _ = _stage_file(fname, raw)
        return {
            **res,
            "staged_id": staged_id,
            "filename": fname,
            "size_bytes": len(raw),
        }

    @application.post("/api/v1/capture/image/ocr")
    async def capture_image_ocr(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        fname = file.filename or "image.png"
        try:
            res = extract_text_from_image_bytes(fname, raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        staged_id, _ = _stage_file(fname, raw)
        return {
            **res,
            "staged_id": staged_id,
            "filename": fname,
            "size_bytes": len(raw),
        }

    @application.post("/api/v1/capture/pdf/extract")
    async def capture_pdf_extract(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        fname = file.filename or "document.pdf"
        try:
            res = extract_text_from_pdf_bytes(fname, raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        staged_id, _ = _stage_file(fname, raw)
        return {
            **res,
            "staged_id": staged_id,
            "filename": fname,
            "size_bytes": len(raw),
        }

    @application.post("/api/v1/capture/save-multimodal")
    def capture_save_multimodal(req: MultimodalSaveRequest) -> dict[str, Any]:
        d_path, c_dir, u_dir = _store_paths(application)
        llm_client_obj = getattr(application.state, "llm_client", None)
        staged_path, orig_name = _resolve_staged_file(req.staged_id)
        if staged_path is None:
            raise HTTPException(status_code=400, detail="Uploaded staged file was not found or expired.")
        if not req.title.strip() or not req.extracted_text.strip():
            raise HTTPException(status_code=400, detail="Title and extracted text cannot be empty.")

        if not req.force_save:
            dup = check_duplicate_memory(
                title=req.title,
                content=req.extracted_text,
                db_path=d_path,
                chroma_dir=c_dir,
            )
            if dup.get("has_duplicates"):
                return {
                    "status": "duplicate_review",
                    "duplicate": _serialize_duplicate_result(dup),
                    "staged_id": req.staged_id,
                }

        file_bytes = staged_path.read_bytes()
        try:
            if req.source_type == "audio":
                saved = save_audio_memory(
                    filename=orig_name,
                    file_bytes=file_bytes,
                    title=req.title,
                    transcript=req.extracted_text,
                    category=req.category,
                    person=req.person,
                    tags=req.tags,
                    summary=req.summary or None,
                    db_path=d_path,
                    chroma_dir=c_dir,
                    uploads_dir=u_dir,
                    llm_client=llm_client_obj,
                )
            elif req.source_type == "image":
                saved = save_image_memory(
                    filename=orig_name,
                    file_bytes=file_bytes,
                    title=req.title,
                    extracted_text=req.extracted_text,
                    category=req.category,
                    person=req.person,
                    tags=req.tags,
                    summary=req.summary or None,
                    db_path=d_path,
                    chroma_dir=c_dir,
                    uploads_dir=u_dir,
                    llm_client=llm_client_obj,
                )
            elif req.source_type == "pdf":
                saved = save_pdf_memory(
                    filename=orig_name,
                    file_bytes=file_bytes,
                    title=req.title,
                    extracted_text=req.extracted_text,
                    page_count=req.page_count,
                    category=req.category,
                    person=req.person,
                    tags=req.tags,
                    summary=req.summary or None,
                    db_path=d_path,
                    chroma_dir=c_dir,
                    uploads_dir=u_dir,
                    llm_client=llm_client_obj,
                )
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported source_type '{req.source_type}'.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            cleanup_staged_upload(staged_path)

        return {"status": "saved", "memory": _serialize_memory(saved)}

    @application.delete("/api/v1/capture/staged/{staged_id}")
    def discard_staged_endpoint(staged_id: str) -> dict[str, bool]:
        staged_path, _ = _resolve_staged_file(staged_id)
        cleaned = cleanup_staged_upload(staged_path)
        return {"cleaned": cleaned}

    @application.get("/api/v1/chat/suggested-questions")
    def suggested_questions_endpoint() -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        items = generate_suggested_questions(db_path=d_path, limit=4)
        return {
            "suggestions": [
                {"label": label, "question": question, "icon": icon}
                for label, question, icon in items
            ]
        }

    @application.get("/api/v1/conversations")
    def conversations_list() -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        convs: list[Conversation] = list_conversations(limit=30, include_empty=False, db_path=d_path)
        return {"conversations": [asdict(c) for c in convs]}

    @application.post("/api/v1/conversations")
    def conversations_create(req: ConversationCreateRequest) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        conv = create_conversation(title=req.title, db_path=d_path)
        return {"conversation": asdict(conv)}

    @application.get("/api/v1/conversations/{conversation_id}")
    def conversation_detail(conversation_id: int) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        conv = get_conversation(conversation_id, db_path=d_path)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        msgs: list[ChatMessage] = list_chat_history(
            limit=100, conversation_id=conversation_id, db_path=d_path
        )
        return {
            "conversation": asdict(conv),
            "messages": [
                {
                    **asdict(m),
                    "created_display": format_timestamp(m.created_at),
                }
                for m in msgs
            ],
        }

    @application.delete("/api/v1/conversations/{conversation_id}")
    def conversation_delete(conversation_id: int) -> dict[str, bool]:
        d_path, _, _ = _store_paths(application)
        deleted = delete_conversation(conversation_id, db_path=d_path)
        return {"deleted": deleted}

    @application.post("/api/v1/chat/ask")
    def chat_ask_endpoint(req: AskRequest) -> dict[str, Any]:
        d_path, c_dir, _ = _store_paths(application)
        llm_client_obj = getattr(application.state, "llm_client", None)
        resp: RAGResponse = ask_recallme(
            question=req.question,
            top_k=req.top_k,
            min_score=req.min_score,
            conversation_id=req.conversation_id,
            db_path=d_path,
            chroma_dir=c_dir,
            llm_client=llm_client_obj,
        )
        return {
            "question": resp.question,
            "answer": resp.answer,
            "found": resp.found,
            "error": resp.error,
            "chat_id": resp.chat_id,
            "conversation_id": resp.conversation_id,
            "rewritten_question": resp.rewritten_question,
            "was_rewritten": resp.was_rewritten,
            "sources": [_serialize_source(s) for s in resp.sources],
            "evidence": _serialize_evidence(resp.evidence),
            "reasoning_chains": list(resp.reasoning_chains),
            "followup_suggestions": list(resp.followup_suggestions),
            "related_previews": list(resp.related_previews),
        }

    @application.post("/api/v1/chat/voice/transcribe")
    async def voice_transcribe_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        fname = file.filename or "voice_question.wav"
        try:
            res = transcribe_voice_recording(filename=fname, file_bytes=raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return res

    @application.post("/api/v1/chat/voice/tts")
    def voice_tts_endpoint(req: TTSRequest) -> Response:
        if not config.VOICE_TTS_ENABLED:
            raise HTTPException(status_code=400, detail="Offline TTS is disabled.")
        try:
            wav_bytes = synthesize_speech_bytes(req.text)
        except (TTSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(content=wav_bytes, media_type="audio/wav")

    @application.get("/api/v1/graph")
    def graph_endpoint(
        entity_types: str | None = None,
        relationship_type: str | None = None,
        search: str = "",
        persist_cache: bool = True,
    ) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        parsed_etypes = (
            [e.strip() for e in entity_types.split(",") if e.strip()]
            if entity_types
            else None
        )
        parsed_rtypes = (
            [relationship_type]
            if relationship_type and relationship_type != "All"
            else None
        )
        graph = build_knowledge_graph(
            entity_types=parsed_etypes,
            relationship_types=parsed_rtypes,
            search_query=search,
            persist_cache=persist_cache,
            db_path=d_path,
        )
        return {
            "nodes": [asdict(n) for n in graph["nodes"]],
            "edges": [asdict(e) for e in graph["edges"]],
            "stats": graph["stats"],
            "available_node_types": graph["available_node_types"],
            "available_edge_types": graph["available_edge_types"],
        }

    @application.get("/api/v1/graph/node/{node_key:path}")
    def graph_node_detail(node_key: str) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        graph = build_knowledge_graph(persist_cache=False, db_path=d_path)
        details = get_node_details(node_key, graph, db_path=d_path)
        if details is None:
            raise HTTPException(status_code=404, detail="Graph node not found.")
        return {
            "node": asdict(details["node"]),
            "connections": [
                {
                    "edge": asdict(c["edge"]),
                    "neighbor": asdict(c["neighbor"]),
                    "direction": c["direction"],
                }
                for c in details["connections"]
            ],
            "source_memories": [_serialize_memory(m) for m in details["source_memories"]],
        }

    @application.post("/api/v1/graph/discover")
    def graph_discover_endpoint() -> dict[str, Any]:
        d_path, c_dir, _ = _store_paths(application)
        llm_client_obj = getattr(application.state, "llm_client", None)
        res = discover_all_missing_relationships(
            db_path=d_path, chroma_dir=c_dir, llm_client=llm_client_obj
        )
        return res

    @application.delete("/api/v1/relationships/{relationship_id}")
    def relationship_delete_endpoint(relationship_id: int) -> dict[str, bool]:
        d_path, _, _ = _store_paths(application)
        return {"deleted": delete_relationship(relationship_id, db_path=d_path)}

    @application.get("/api/v1/timeline")
    def timeline_list_endpoint(
        year: str | None = None,
        month: str | None = None,
        category: str | None = None,
        person: str | None = None,
        technology: str | None = None,
        project: str | None = None,
        sort_order: str = "newest",
    ) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        rows = list_timeline_events(
            year=year,
            month=month,
            category=category,
            person=person,
            technology=technology,
            project=project,
            sort_order=sort_order,
            db_path=d_path,
        )
        options = get_timeline_filter_options(db_path=d_path)
        stats = get_timeline_stats(db_path=d_path)
        return {
            "events": [
                {
                    "event": _serialize_timeline_event(row["event"]),
                    "memory": _serialize_memory(row["memory"]),
                    "event_date_display": row["event_date_display"],
                    "saved_date_display": row["saved_date_display"],
                }
                for row in rows
            ],
            "filter_options": options,
            "categories": list(config.TIMELINE_CATEGORIES),
            "date_precisions": list(config.TIMELINE_DATE_PRECISIONS),
            "stats": {
                "total_events": stats["total_events"],
                "dated_events": stats["dated_events"],
                "unknown_date_events": stats["unknown_date_events"],
                "events_by_category": stats["events_by_category"],
            },
        }

    @application.post("/api/v1/timeline/events")
    def timeline_create_endpoint(req: TimelineEventCreateRequest) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        try:
            ev = create_timeline_event(
                memory_id=req.memory_id,
                event_title=req.event_title,
                event_description=req.event_description,
                event_date="" if req.date_precision == "unknown" else req.event_date,
                date_precision=None if req.date_precision == "auto" else req.date_precision,
                event_category=req.event_category,
                entities=req.entities,
                is_manual=True,
                strict_date=True,
                db_path=d_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"event": _serialize_timeline_event(ev)}

    @application.put("/api/v1/timeline/events/{event_id}")
    def timeline_update_endpoint(
        event_id: int, req: TimelineEventUpdateRequest
    ) -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        try:
            ev = update_timeline_event(
                event_id=event_id,
                event_title=req.event_title,
                event_description=req.event_description,
                event_date="" if req.date_precision == "unknown" else req.event_date,
                date_precision=req.date_precision,
                event_category=req.event_category,
                entities=req.entities,
                strict_date=True,
                db_path=d_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if ev is None:
            raise HTTPException(status_code=404, detail="Timeline event not found.")
        return {"event": _serialize_timeline_event(ev)}

    @application.delete("/api/v1/timeline/events/{event_id}")
    def timeline_delete_endpoint(event_id: int) -> dict[str, bool]:
        d_path, _, _ = _store_paths(application)
        return {"deleted": delete_timeline_event(event_id, db_path=d_path)}

    @application.post("/api/v1/timeline/extract")
    def timeline_extract_endpoint() -> dict[str, int]:
        d_path, _, _ = _store_paths(application)
        llm_client_obj = getattr(application.state, "llm_client", None)
        return backfill_timeline_events(db_path=d_path, llm_client=llm_client_obj)

    @application.get("/api/v1/insights")
    def insights_endpoint() -> dict[str, Any]:
        d_path, _, _ = _store_paths(application)
        insights = get_personal_insights(limit=10, db_path=d_path)
        stats = get_memory_stats(db_path=d_path)
        activity = get_memory_activity(days=14, db_path=d_path)
        tl_stats = insights["timeline_stats"]
        return {
            "stats": stats,
            "activity": activity,
            "top_technologies": insights["top_technologies"],
            "top_people": insights["top_people"],
            "active_projects": insights["active_projects"],
            "top_courses": insights["top_courses"],
            "knowledge_areas": insights["knowledge_areas"],
            "top_tags": insights["top_tags"],
            "recent_relationships": insights["recent_relationships"],
            "recently_connected_memories": insights["recently_connected_memories"],
            "total_relationships": insights["total_relationships"],
            "timeline_stats": {
                "total_events": tl_stats["total_events"],
                "dated_events": tl_stats["dated_events"],
                "unknown_date_events": tl_stats["unknown_date_events"],
                "events_by_category": tl_stats["events_by_category"],
                "learning_activity": tl_stats["learning_activity"],
                "recent_events": [
                    {
                        "event": _serialize_timeline_event(row["event"]),
                        "memory_id": row["memory"].id,
                        "memory_title": row["memory"].title,
                        "saved_date_display": row["saved_date_display"],
                    }
                    for row in tl_stats["recent_events"]
                ],
            },
        }

    @application.get("/api/v1/settings")
    def settings_endpoint() -> dict[str, Any]:
        d_path, c_dir, _ = _store_paths(application)
        sql_stats = get_memory_stats(db_path=d_path)
        vec_stats = get_vector_store_stats(chroma_dir=c_dir, db_path=d_path)
        active_model = os.getenv("GEMINI_MODEL", "").strip() or config.GEMINI_MODEL
        return {
            "product": config.APP_NAME,
            "provider": config.LLM_PROVIDER,
            "active_model": active_model,
            "embedding_backend": get_active_embedding_backend(),
            "env_detected": config.ENV_FILE_PATH.exists(),
            "gemini_configured": config.is_gemini_configured(),
            "voice_enabled": config.VOICE_ENABLED,
            "tts_enabled": config.VOICE_TTS_ENABLED,
            "tts_available": is_tts_available(),
            "max_upload_size_mb": config.MAX_UPLOAD_SIZE_MB,
            "sqlite_path": str(d_path or config.DATABASE_PATH),
            "memory_stats": sql_stats,
            "vector_stats": vec_stats,
        }

    @application.post("/api/v1/settings/test-gemini")
    def settings_test_gemini() -> dict[str, Any]:
        llm_client_obj = getattr(application.state, "llm_client", None)
        ok, msg = check_gemini_connection(client=llm_client_obj)
        return {"ok": ok, "message": msg}

    @application.post("/api/v1/settings/rebuild-index")
    def settings_rebuild_index() -> dict[str, int]:
        d_path, c_dir, _ = _store_paths(application)
        chunks = rebuild_vector_index(
            list_memories(db_path=d_path),
            chroma_dir=c_dir,
            db_path=d_path,
        )
        return {"chunks_indexed": chunks}

    @application.post("/api/v1/settings/backfill-smart")
    def settings_backfill_smart() -> dict[str, int]:
        d_path, c_dir, _ = _store_paths(application)
        llm_client_obj = getattr(application.state, "llm_client", None)
        return backfill_smart_metadata(
            db_path=d_path, chroma_dir=c_dir, llm_client=llm_client_obj
        )

    return application


app = create_app()
