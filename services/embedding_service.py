"""Embedding generation and ChromaDB semantic search service for RecallMe AI."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import chromadb
from sentence_transformers import SentenceTransformer

from database.models import Memory
from utils.config import CHROMA_DB_PATH, EMBEDDING_MODEL
from utils.helpers import clean_whitespace

COLLECTION_NAME = "recallme_memories"


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model (offline-first if cached)."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def get_chroma_collection(chroma_dir: Path | None = None) -> chromadb.Collection:
    """Open the persistent ChromaDB client and return the memories collection."""
    target_dir = Path(chroma_dir) if chroma_dir is not None else CHROMA_DB_PATH
    target_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(target_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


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
    texts: list[str], model_name: str = EMBEDDING_MODEL
) -> list[list[float]]:
    """Generate normalized vector embeddings for a list of text strings."""
    if not texts:
        return []
    model = get_embedding_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def delete_memory_embeddings(
    memory_id: int, chroma_dir: Path | None = None
) -> None:
    """Remove all vector chunks belonging to a specific SQLite memory ID."""
    collection = get_chroma_collection(chroma_dir)
    collection.delete(where={"memory_id": int(memory_id)})


def index_memory(
    memory: Memory,
    chroma_dir: Path | None = None,
    model_name: str = EMBEDDING_MODEL,
) -> int:
    """Chunk, embed, and store a memory in ChromaDB linked to its SQLite ID."""
    collection = get_chroma_collection(chroma_dir)

    # Clear old chunks first so updates do not leave stale vectors behind
    collection.delete(where={"memory_id": int(memory.id)})

    index_text = build_memory_index_text(memory)
    chunks = chunk_text(index_text)
    if not chunks:
        return 0

    embeddings = generate_embeddings(chunks, model_name=model_name)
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


def get_indexed_memory_ids(chroma_dir: Path | None = None) -> set[int]:
    """Return the set of SQLite memory IDs currently indexed in ChromaDB."""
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
) -> dict[str, int]:
    """Index any SQLite memories not yet present in ChromaDB without duplicating work."""
    indexed_ids = get_indexed_memory_ids(chroma_dir)
    newly_indexed = 0
    chunks_added = 0

    for memory in memories:
        if memory.id not in indexed_ids:
            chunks_added += index_memory(
                memory, chroma_dir=chroma_dir, model_name=model_name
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
) -> int:
    """Re-embed all SQLite memories into ChromaDB cleanly."""
    collection = get_chroma_collection(chroma_dir)
    existing = collection.get(include=[])
    existing_ids = existing.get("ids") or []
    if existing_ids:
        collection.delete(ids=existing_ids)

    total_chunks = 0
    for memory in memories:
        total_chunks += index_memory(
            memory, chroma_dir=chroma_dir, model_name=model_name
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
) -> list[dict[str, Any]]:
    """Search memories semantically using natural language and return ranked memory hits."""
    cleaned_query = clean_whitespace(query)
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")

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

    query_embedding = generate_embeddings([cleaned_query], model_name=model_name)[0]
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

    best_by_memory: dict[int, dict[str, Any]] = {}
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


def get_vector_store_stats(chroma_dir: Path | None = None) -> dict[str, Any]:
    """Return current chunk count and indexed memory count in ChromaDB."""
    collection = get_chroma_collection(chroma_dir)
    chunk_count = collection.count()
    indexed_ids = get_indexed_memory_ids(chroma_dir)
    return {
        "chunk_count": chunk_count,
        "indexed_memories": len(indexed_ids),
        "embedding_model": EMBEDDING_MODEL,
        "chroma_dir": str(Path(chroma_dir) if chroma_dir is not None else CHROMA_DB_PATH),
    }
