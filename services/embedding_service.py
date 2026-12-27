"""Embedding generation and semantic search service for RecallMe AI.

Supports two backends:
- "local": SentenceTransformer (all-MiniLM-L6-v2) + persistent ChromaDB collection.
- "gemini": Google Gemini embeddings (gemini-embedding-001) + SQLite memory_vectors table
  for <= 512 MB cloud deployments where PyTorch/ChromaDB/Whisper are omitted.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from database.db import get_connection
from database.models import Memory
from utils import config
from utils.config import CHROMA_DB_PATH, EMBEDDING_MODEL
from utils.helpers import clean_whitespace

COLLECTION_NAME = "recallme_memories"
logger = logging.getLogger(__name__)


def is_local_ml_available() -> bool:
    """Return True when local SentenceTransformers and ChromaDB packages are installed."""
    return (
        importlib.util.find_spec("sentence_transformers") is not None
        and importlib.util.find_spec("chromadb") is not None
    )


def get_active_embedding_backend() -> str:
    """Resolve the active embedding backend ('local' or 'gemini')."""
    raw_provider = (
        os.getenv("EMBEDDING_PROVIDER", config.EMBEDDING_PROVIDER) or "auto"
    ).strip().lower()
    if raw_provider == "gemini":
        return "gemini"
    if raw_provider == "local":
        return "local"

    raw_lite = os.getenv("RECALLME_LITE_MODE")
    lite_mode = (
        raw_lite.strip().lower() in ("1", "true", "yes", "on")
        if raw_lite is not None and raw_lite.strip()
        else config.RECALLME_LITE_MODE
    )
    if lite_mode or not is_local_ml_available():
        return "gemini"
    return "local"


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> Any:
    """Load and cache the SentenceTransformer embedding model (lazy import)."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def get_chroma_collection(chroma_dir: Path | None = None) -> Any:
    """Open the persistent ChromaDB client and return the memories collection (lazy import)."""
    import chromadb

    target_dir = Path(chroma_dir) if chroma_dir is not None else CHROMA_DB_PATH
    target_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(target_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _l2_normalize(vector: list[float]) -> list[float]:
    """Return an L2-normalized float list in pure Python."""
    floats = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in floats))
    if norm <= 0.0:
        return [0.0 for _ in floats]
    return [x / norm for x in floats]


def _cosine_dot(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute clamped cosine similarity [0, 1] between two normalized vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    score = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    return max(0.0, min(1.0, score))


def _resolve_gemini_embed_key(api_key: str | None = None) -> str:
    """Resolve a non-placeholder Gemini API key without exposing it."""
    key = (
        api_key
        if api_key is not None
        else (os.getenv("GEMINI_API_KEY", "").strip() or config.GEMINI_API_KEY)
    )
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured for Gemini semantic embeddings."
        )
    return key


def _generate_gemini_embeddings(
    texts: list[str],
    model_name: str | None = None,
    output_dim: int | None = None,
    api_key: str | None = None,
    client: Any | None = None,
) -> list[list[float]]:
    """Generate L2-normalized embeddings via Google GenAI SDK."""
    if not texts:
        return []

    from google import genai
    from google.genai import types

    resolved_model = (
        model_name
        or os.getenv("GEMINI_EMBEDDING_MODEL", "").strip()
        or config.GEMINI_EMBEDDING_MODEL
    )
    resolved_dim = max(
        64,
        int(output_dim if output_dim is not None else config.GEMINI_EMBEDDING_DIM),
    )
    if client is None:
        resolved_key = _resolve_gemini_embed_key(api_key=api_key)
        active_client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=30000),
        )
    else:
        active_client = client

    vectors: list[list[float]] = []
    batch_size = 50
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = active_client.models.embed_content(
            model=resolved_model,
            contents=batch,
            config=types.EmbedContentConfig(output_dimensionality=resolved_dim),
        )
        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"Gemini embed_content returned {len(embeddings)} embeddings for {len(batch)} inputs."
            )
        for item in embeddings:
            vals = list(getattr(item, "values", None) or [])
            if not vals:
                raise RuntimeError("Gemini embed_content returned an empty vector.")
            vectors.append(_l2_normalize(vals))

    return vectors


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping word-boundary chunks for embedding."""
    cleaned = " ".join(clean_whitespace(text).split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on a space so words are not split mid-word
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def build_memory_index_text(memory: Memory) -> str:
    """Combine a memory's text, summary, tags, and extracted entities for embedding."""
    parts = [f"Title: {memory.title}", f"Category: {memory.category}"]
    if memory.person:
        parts.append(f"Person: {memory.person}")
    if memory.tags:
        parts.append(f"Tags: {', '.join(memory.tags)}")
    if memory.entities:
        entity_items: list[str] = []
        for vals in memory.entities.values():
            entity_items.extend(vals)
        if entity_items:
            parts.append(f"Entities: {', '.join(dict.fromkeys(entity_items))}")
    if memory.summary:
        parts.append(f"Summary: {memory.summary}")

    body = memory.extracted_text or memory.original_content
    if body:
        parts.append(f"Content: {body}")

    return "\n".join(parts)


def generate_embeddings(
    texts: list[str],
    model_name: str = EMBEDDING_MODEL,
    backend: str | None = None,
    api_key: str | None = None,
    embedding_client: Any | None = None,
) -> list[list[float]]:
    """Generate normalized vector embeddings using local SentenceTransformer or Gemini API."""
    if not texts:
        return []
    active_backend = backend or get_active_embedding_backend()
    if active_backend == "gemini":
        gem_model = (
            None
            if model_name == EMBEDDING_MODEL
            else model_name
        )
        return _generate_gemini_embeddings(
            texts,
            model_name=gem_model,
            api_key=api_key,
            client=embedding_client,
        )

    model = get_embedding_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def _ensure_memory_vectors_table(conn: Any) -> None:
    """Ensure SQLite memory_vectors exists for databases initialized before Update 5."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_vectors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_id INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            embedding_json TEXT NOT NULL,
            model_name TEXT NOT NULL DEFAULT 'gemini-embedding-001',
            category TEXT NOT NULL DEFAULT '',
            source_type TEXT NOT NULL DEFAULT 'text',
            title TEXT NOT NULL DEFAULT '',
            person TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '',
            tags TEXT NOT NULL DEFAULT '',
            UNIQUE (memory_id, chunk_index),
            FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
        )
        """
    )


def delete_memory_embeddings(
    memory_id: int,
    chroma_dir: Path | None = None,
    db_path: Path | None = None,
) -> None:
    """Remove all vector chunks belonging to a specific SQLite memory ID."""
    if get_active_embedding_backend() == "gemini":
        with get_connection(db_path) as conn:
            _ensure_memory_vectors_table(conn)
            conn.execute(
                "DELETE FROM memory_vectors WHERE memory_id = ?",
                (int(memory_id),),
            )
        return

    collection = get_chroma_collection(chroma_dir)
    collection.delete(where={"memory_id": int(memory_id)})


def index_memory(
    memory: Memory,
    chroma_dir: Path | None = None,
    model_name: str = EMBEDDING_MODEL,
    db_path: Path | None = None,
    api_key: str | None = None,
    embedding_client: Any | None = None,
) -> int:
    """Chunk, embed, and store a memory in the active vector store."""
    index_text = build_memory_index_text(memory)
    chunks = chunk_text(index_text)

    if get_active_embedding_backend() == "gemini":
        with get_connection(db_path) as conn:
            _ensure_memory_vectors_table(conn)
            conn.execute(
                "DELETE FROM memory_vectors WHERE memory_id = ?",
                (int(memory.id),),
            )
            if not chunks:
                return 0
            embeddings = generate_embeddings(
                chunks,
                model_name=model_name,
                backend="gemini",
                api_key=api_key,
                embedding_client=embedding_client,
            )
            resolved_model = (
                config.GEMINI_EMBEDDING_MODEL
                if model_name == EMBEDDING_MODEL
                else model_name
            )
            tags_str = ", ".join(memory.tags)
            for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO memory_vectors (
                        memory_id, chunk_index, chunk_text, embedding_json,
                        model_name, category, source_type, title, person, created_at, tags
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(memory.id),
                        int(idx),
                        chunk,
                        json.dumps(emb),
                        resolved_model,
                        memory.category,
                        memory.source_type,
                        memory.title,
                        memory.person,
                        memory.created_at,
                        tags_str,
                    ),
                )
        return len(chunks)

    collection = get_chroma_collection(chroma_dir)

    # Clear old chunks first so updates do not leave stale vectors behind
    collection.delete(where={"memory_id": int(memory.id)})

    if not chunks:
        return 0

    embeddings = generate_embeddings(
        chunks,
        model_name=model_name,
        backend="local",
        api_key=api_key,
        embedding_client=embedding_client,
    )
    ids = [f"mem_{memory.id}_chunk_{idx}" for idx in range(len(chunks))]
    metadatas = [
        {
            "memory_id": int(memory.id),
            "chunk_index": int(idx),
            "title": memory.title,
            "category": memory.category,
            "person": memory.person,
            "source_type": memory.source_type,
            "created_at": memory.created_at,
            "tags": ", ".join(memory.tags),
        }
        for idx in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )
    return len(chunks)


def get_indexed_memory_ids(
    chroma_dir: Path | None = None,
    db_path: Path | None = None,
) -> set[int]:
    """Return the set of SQLite memory IDs currently indexed in the active vector store."""
    if get_active_embedding_backend() == "gemini":
        with get_connection(db_path) as conn:
            _ensure_memory_vectors_table(conn)
            rows = conn.execute(
                "SELECT DISTINCT memory_id FROM memory_vectors"
            ).fetchall()
        return {int(row["memory_id"]) for row in rows}

    collection = get_chroma_collection(chroma_dir)
    total = collection.count()
    if total == 0:
        return set()

    result = collection.get(include=["metadatas"])
    metadatas = result.get("metadatas") or []
    return {
        int(meta["memory_id"])
        for meta in metadatas
        if meta and "memory_id" in meta
    }


def sync_unindexed_memories(
    memories: list[Memory],
    chroma_dir: Path | None = None,
    model_name: str = EMBEDDING_MODEL,
    db_path: Path | None = None,
    api_key: str | None = None,
    embedding_client: Any | None = None,
) -> dict[str, int]:
    """Index any SQLite memories not yet present in the vector store without duplicating work."""
    indexed_ids = get_indexed_memory_ids(chroma_dir, db_path=db_path)
    newly_indexed = 0
    chunks_added = 0

    for memory in memories:
        if memory.id not in indexed_ids:
            chunks_added += index_memory(
                memory,
                chroma_dir=chroma_dir,
                model_name=model_name,
                db_path=db_path,
                api_key=api_key,
                embedding_client=embedding_client,
            )
            newly_indexed += 1

    return {
        "newly_indexed": newly_indexed,
        "chunks_added": chunks_added,
        "already_indexed": len(memories) - newly_indexed,
    }


def rebuild_vector_index(
    memories: list[Memory],
    chroma_dir: Path | None = None,
    model_name: str = EMBEDDING_MODEL,
    db_path: Path | None = None,
    api_key: str | None = None,
    embedding_client: Any | None = None,
) -> int:
    """Re-embed all SQLite memories cleanly into the active vector store."""
    if get_active_embedding_backend() == "gemini":
        with get_connection(db_path) as conn:
            _ensure_memory_vectors_table(conn)
            conn.execute("DELETE FROM memory_vectors")
    else:
        collection = get_chroma_collection(chroma_dir)
        existing = collection.get(include=[])
        existing_ids = existing.get("ids") or []
        if existing_ids:
            collection.delete(ids=existing_ids)

    total_chunks = 0
    for memory in memories:
        total_chunks += index_memory(
            memory,
            chroma_dir=chroma_dir,
            model_name=model_name,
            db_path=db_path,
            api_key=api_key,
            embedding_client=embedding_client,
        )
    return total_chunks


def semantic_search(
    query: str,
    top_k: int = 5,
    category: str | None = None,
    source_type: str | None = None,
    min_score: float = 0.0,
    chroma_dir: Path | None = None,
    model_name: str = EMBEDDING_MODEL,
    db_path: Path | None = None,
    api_key: str | None = None,
    embedding_client: Any | None = None,
) -> list[dict[str, Any]]:
    """Search memories semantically using natural language and return ranked memory hits."""
    cleaned_query = clean_whitespace(query)
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")

    if get_active_embedding_backend() == "gemini":
        conditions: list[str] = []
        params: list[object] = []
        if category and category != "All":
            conditions.append("category = ?")
            params.append(category)
        if source_type and source_type != "All":
            conditions.append("source_type = ?")
            params.append(source_type)

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with get_connection(db_path) as conn:
            _ensure_memory_vectors_table(conn)
            rows = conn.execute(
                f"""
                SELECT memory_id, chunk_index, chunk_text, embedding_json,
                       title, category, person, source_type, created_at, tags
                FROM memory_vectors
                {where_sql}
                """,
                params,
            ).fetchall()

        if not rows:
            return []

        query_embedding = generate_embeddings(
            [cleaned_query],
            model_name=model_name,
            backend="gemini",
            api_key=api_key,
            embedding_client=embedding_client,
        )[0]

        best_by_memory: dict[int, dict[str, Any]] = {}
        for row in rows:
            try:
                vec = json.loads(row["embedding_json"])
            except Exception:
                continue
            similarity = _cosine_dot(query_embedding, vec)
            if similarity < min_score:
                continue

            memory_id = int(row["memory_id"])
            chunk_idx = int(row["chunk_index"])
            existing = best_by_memory.get(memory_id)
            if existing is None or similarity > existing["score"]:
                best_by_memory[memory_id] = {
                    "memory_id": memory_id,
                    "score": similarity,
                    "matched_text": str(row["chunk_text"] or ""),
                    "chunk_id": f"mem_{memory_id}_chunk_{chunk_idx}",
                    "metadata": {
                        "memory_id": memory_id,
                        "chunk_index": chunk_idx,
                        "title": str(row["title"] or ""),
                        "category": str(row["category"] or ""),
                        "person": str(row["person"] or ""),
                        "source_type": str(row["source_type"] or ""),
                        "created_at": str(row["created_at"] or ""),
                        "tags": str(row["tags"] or ""),
                    },
                }

        ranked = sorted(best_by_memory.values(), key=lambda item: item["score"], reverse=True)
        return ranked[:top_k]

    collection = get_chroma_collection(chroma_dir)
    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    where_clauses: list[dict[str, Any]] = []
    if category and category != "All":
        where_clauses.append({"category": category})
    if source_type and source_type != "All":
        where_clauses.append({"source_type": source_type})

    where_filter: dict[str, Any] | None = None
    if len(where_clauses) == 1:
        where_filter = where_clauses[0]
    elif len(where_clauses) > 1:
        where_filter = {"$and": where_clauses}

    query_embedding = generate_embeddings(
        [cleaned_query],
        model_name=model_name,
        backend="local",
        api_key=api_key,
        embedding_client=embedding_client,
    )[0]
    # Fetch extra chunks so deduplication by memory_id still yields up to top_k memories
    n_results = min(max(top_k * 3, top_k), total_chunks)

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter is not None:
        query_kwargs["where"] = where_filter

    raw_results = collection.query(**query_kwargs)
    ids_list = (raw_results.get("ids") or [[]])[0]
    docs_list = (raw_results.get("documents") or [[]])[0]
    metas_list = (raw_results.get("metadatas") or [[]])[0]
    dists_list = (raw_results.get("distances") or [[]])[0]

    best_by_memory = {}
    for chunk_id, doc_text, meta, distance in zip(
        ids_list, docs_list, metas_list, dists_list
    ):
        if not meta or "memory_id" not in meta:
            continue
        memory_id = int(meta["memory_id"])
        # Cosine distance is in [0, 2]; convert to similarity score in [0, 1]
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        if similarity < min_score:
            continue

        existing = best_by_memory.get(memory_id)
        if existing is None or similarity > existing["score"]:
            best_by_memory[memory_id] = {
                "memory_id": memory_id,
                "score": similarity,
                "matched_text": doc_text or "",
                "chunk_id": chunk_id,
                "metadata": meta,
            }

    ranked = sorted(best_by_memory.values(), key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]


def get_vector_store_stats(
    chroma_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Return current chunk count and indexed memory count in the active vector store."""
    backend = get_active_embedding_backend()
    if backend == "gemini":
        with get_connection(db_path) as conn:
            _ensure_memory_vectors_table(conn)
            chunk_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM memory_vectors"
            ).fetchone()
            mem_row = conn.execute(
                "SELECT COUNT(DISTINCT memory_id) AS cnt FROM memory_vectors"
            ).fetchone()
        return {
            "chunk_count": int(chunk_row["cnt"]) if chunk_row else 0,
            "indexed_memories": int(mem_row["cnt"]) if mem_row else 0,
            "embedding_model": config.GEMINI_EMBEDDING_MODEL,
            "embedding_backend": "gemini",
            "chroma_dir": str(Path(db_path) if db_path is not None else config.DATABASE_PATH),
        }

    collection = get_chroma_collection(chroma_dir)
    chunk_count = collection.count()
    indexed_ids = get_indexed_memory_ids(chroma_dir)
    return {
        "chunk_count": chunk_count,
        "indexed_memories": len(indexed_ids),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_backend": "local",
        "chroma_dir": str(Path(chroma_dir) if chroma_dir is not None else CHROMA_DB_PATH),
    }
