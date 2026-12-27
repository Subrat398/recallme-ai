"""CRUD, filtering, and statistics service for RecallMe AI memories."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import logging
from pathlib import Path
import sqlite3
from typing import Any

from database.db import get_connection
from database.models import Memory
from services.embedding_service import (
    delete_memory_embeddings,
    get_active_embedding_backend,
    get_indexed_memory_ids,
    index_memory,
    semantic_search,
)
from services.smart_memory_service import (
    ENTITY_TYPES,
    enrich_memory_content,
    flatten_entities,
    validate_entities_dict,
)
from utils import config
from utils.config import DEFAULT_CATEGORIES, SOURCE_TYPES
from utils.helpers import clean_whitespace, generate_fallback_summary, parse_tags

logger = logging.getLogger(__name__)


def _fts_table_exists(conn: sqlite3.Connection) -> bool:
    """Return True if the memories_fts virtual table is initialized in this DB."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories_fts'"
    ).fetchone()
    return row is not None


def _upsert_memory_fts(
    conn: sqlite3.Connection,
    memory_id: int,
    title: str,
    content: str,
    summary: str,
    person: str,
    tags: list[str],
    entities: dict[str, list[str]] | None = None,
) -> None:
    """Insert or update a memory's entry in the SQLite FTS5 index."""
    if not _fts_table_exists(conn):
        return
    conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (memory_id,))
    flat_entities = ", ".join(flatten_entities(entities))
    conn.execute(
        """
        INSERT INTO memories_fts (rowid, title, content, summary, person, tags, entities)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (memory_id, title, content, summary, person, ", ".join(tags), flat_entities),
    )


def _delete_memory_fts(conn: sqlite3.Connection, memory_id: int) -> None:
    """Remove a deleted memory from the SQLite FTS5 index."""
    if not _fts_table_exists(conn):
        return
    conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (memory_id,))


def _should_sync_vectors(
    sync_vector: bool, db_path: Path | None, chroma_dir: Path | None
) -> bool:
    """Sync vectors unless an isolated local test db_path lacks an isolated chroma_dir."""
    if not sync_vector:
        return False
    if get_active_embedding_backend() == "gemini":
        return True
    if chroma_dir is not None:
        return True
    return db_path is None


def _current_iso_timestamp() -> str:
    """Return the current local date and time in ISO-8601 format."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sync_memory_tags(conn: sqlite3.Connection, memory_id: int, tags: list[str]) -> None:
    """Replace the tag associations for a memory inside an active transaction."""
    conn.execute("DELETE FROM memory_tags WHERE memory_id = ?", (memory_id,))

    for tag_name in tags:
        conn.execute(
            "INSERT OR IGNORE INTO tags (tag_name) VALUES (?)",
            (tag_name,),
        )
        tag_row = conn.execute(
            "SELECT id FROM tags WHERE tag_name = ?",
            (tag_name,),
        ).fetchone()
        if tag_row is not None:
            conn.execute(
                "INSERT OR IGNORE INTO memory_tags (memory_id, tag_id) VALUES (?, ?)",
                (memory_id, tag_row["id"]),
            )

    # Remove orphaned tags that are no longer linked to any memory
    conn.execute(
        "DELETE FROM tags WHERE id NOT IN (SELECT DISTINCT tag_id FROM memory_tags)"
    )


def _fetch_tags_for_memories(
    conn: sqlite3.Connection, memory_ids: list[int]
) -> dict[int, list[str]]:
    """Fetch tags for multiple memory IDs in a single query."""
    if not memory_ids:
        return {}

    placeholders = ",".join("?" for _ in memory_ids)
    rows = conn.execute(
        f"""
        SELECT mt.memory_id, t.tag_name
        FROM memory_tags mt
        JOIN tags t ON t.id = mt.tag_id
        WHERE mt.memory_id IN ({placeholders})
        ORDER BY t.tag_name ASC
        """,
        memory_ids,
    ).fetchall()

    tags_by_memory: dict[int, list[str]] = {mid: [] for mid in memory_ids}
    for row in rows:
        tags_by_memory[row["memory_id"]].append(row["tag_name"])
    return tags_by_memory


def _sync_memory_entities(
    conn: sqlite3.Connection,
    memory_id: int,
    entities: dict[str, list[str]],
) -> None:
    """Replace structured extracted entities for a memory inside an active transaction."""
    conn.execute("DELETE FROM memory_entities WHERE memory_id = ?", (memory_id,))
    cleaned = validate_entities_dict(entities)
    for entity_type in ENTITY_TYPES:
        for val in cleaned.get(entity_type, []):
            conn.execute(
                """
                INSERT OR IGNORE INTO memory_entities (memory_id, entity_type, entity_value)
                VALUES (?, ?, ?)
                """,
                (memory_id, entity_type, val),
            )


def _fetch_entities_for_memories(
    conn: sqlite3.Connection, memory_ids: list[int]
) -> dict[int, dict[str, list[str]]]:
    """Fetch structured extracted entities for multiple memory IDs in one query."""
    if not memory_ids:
        return {}
    placeholders = ",".join("?" for _ in memory_ids)
    rows = conn.execute(
        f"""
        SELECT memory_id, entity_type, entity_value
        FROM memory_entities
        WHERE memory_id IN ({placeholders})
        ORDER BY entity_type ASC, entity_value ASC
        """,
        memory_ids,
    ).fetchall()
    result: dict[int, dict[str, list[str]]] = {mid: {} for mid in memory_ids}
    for row in rows:
        mid = int(row["memory_id"])
        etype = str(row["entity_type"])
        result[mid].setdefault(etype, []).append(str(row["entity_value"]))
    return result


def _row_to_memory(
    row: sqlite3.Row,
    tags: list[str],
    entities: dict[str, list[str]] | None = None,
) -> Memory:
    """Convert a SQLite row, tag list, and entity dict into a Memory dataclass."""
    return Memory(
        id=row["id"],
        title=row["title"],
        original_content=row["original_content"],
        extracted_text=row["extracted_text"],
        summary=row["summary"],
        category=row["category"],
        person=row["person"],
        source_type=row["source_type"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        tags=tags,
        entities=dict(entities) if entities else {},
    )


def create_memory(
    title: str,
    original_content: str,
    category: str = "Important Information",
    person: str = "",
    tags: str | list[str] | None = None,
    source_type: str = "text",
    extracted_text: str | None = None,
    summary: str | None = None,
    entities: dict[str, list[str]] | None = None,
    auto_enrich: bool | None = None,
    overwrite_tags: bool = False,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    sync_vector: bool = True,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
    discover_connections: bool | None = None,
    extract_timeline: bool | None = None,
) -> Memory:
    """Validate and save a new memory along with AI summary, tags, and extracted entities."""
    cleaned_title = clean_whitespace(title)
    cleaned_content = clean_whitespace(original_content)

    if not cleaned_title:
        raise ValueError("Title cannot be empty.")
    if not cleaned_content:
        raise ValueError("Memory content cannot be empty.")
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"Unsupported source_type '{source_type}'.")

    cleaned_category = category.strip() if category and category.strip() else "Important Information"
    if cleaned_category not in DEFAULT_CATEGORIES:
        cleaned_category = "Important Information"

    cleaned_person = clean_whitespace(person)
    cleaned_extracted = (
        clean_whitespace(extracted_text) if extracted_text is not None else cleaned_content
    )
    has_manual_summary = bool(summary and summary.strip())
    parsed_tags = parse_tags(tags)
    validated_entities = validate_entities_dict(entities) if entities is not None else {}

    should_enrich = (
        (config.SMART_MEMORY_ENABLED and (llm_client is not None or db_path is None))
        if auto_enrich is None
        else bool(auto_enrich)
    )
    need_ai = should_enrich and (
        not has_manual_summary
        or not parsed_tags
        or overwrite_tags
        or entities is None
    )

    ai_result: dict[str, Any] = {"summary": "", "tags": [], "entities": {}, "enriched": False}
    if need_ai:
        existing_vocab = list_all_tags(db_path=db_path)
        ai_result = enrich_memory_content(
            title=cleaned_title,
            content=cleaned_extracted or cleaned_content,
            category=cleaned_category,
            person=cleaned_person,
            source_type=source_type,
            existing_tags=existing_vocab,
            api_key=api_key,
            model=model,
            client=llm_client,
        )

    if has_manual_summary:
        cleaned_summary = clean_whitespace(summary or "")
    elif ai_result.get("summary"):
        cleaned_summary = str(ai_result["summary"])
    else:
        cleaned_summary = generate_fallback_summary(cleaned_extracted or cleaned_content)

    # Preserve manually chosen tags unless overwrite_tags is explicitly enabled
    if parsed_tags and not overwrite_tags:
        final_tags = parsed_tags
    elif parsed_tags and overwrite_tags:
        final_tags = parse_tags(list(parsed_tags) + list(ai_result.get("tags") or []))[
            : max(len(parsed_tags), config.SMART_AUTO_TAG_MAX)
        ]
    else:
        final_tags = parse_tags(ai_result.get("tags") or [])[: config.SMART_AUTO_TAG_MAX]

    if entities is not None:
        final_entities = validated_entities
    else:
        final_entities = validate_entities_dict(ai_result.get("entities") or {})

    timestamp = _current_iso_timestamp()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO memories (
                title, original_content, extracted_text, summary,
                category, person, source_type, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cleaned_title,
                cleaned_content,
                cleaned_extracted,
                cleaned_summary,
                cleaned_category,
                cleaned_person,
                source_type,
                timestamp,
                timestamp,
            ),
        )
        memory_id = int(cursor.lastrowid)
        _sync_memory_tags(conn, memory_id, final_tags)
        _sync_memory_entities(conn, memory_id, final_entities)
        _upsert_memory_fts(
            conn=conn,
            memory_id=memory_id,
            title=cleaned_title,
            content=cleaned_extracted or cleaned_content,
            summary=cleaned_summary,
            person=cleaned_person,
            tags=final_tags,
            entities=final_entities,
        )

    created = get_memory_by_id(memory_id, db_path=db_path)
    if created is None:
        raise RuntimeError("Memory was inserted but could not be retrieved.")

    if _should_sync_vectors(sync_vector, db_path, chroma_dir):
        try:
            index_memory(created, chroma_dir=chroma_dir, db_path=db_path, api_key=api_key)
        except Exception as exc:
            logger.warning("Failed to index memory #%s in vector store: %s", created.id, exc)

    should_connect = (
        (should_enrich and config.CONNECTIONS_ENABLED)
        if discover_connections is None
        else bool(discover_connections)
    )
    if should_connect:
        try:
            from services.connection_service import discover_relationships_for_memory

            discover_relationships_for_memory(
                created,
                db_path=db_path,
                chroma_dir=chroma_dir,
                api_key=api_key,
                model=model,
                llm_client=llm_client,
            )
        except Exception as exc:
            logger.warning(
                "Relationship discovery skipped for memory #%s: %s",
                created.id,
                exc,
            )

    should_extract_timeline = (
        (config.TIMELINE_ENABLED and db_path is None)
        if extract_timeline is None
        else bool(extract_timeline)
    )
    if should_extract_timeline:
        try:
            from services.timeline_service import extract_and_save_timeline_events

            extract_and_save_timeline_events(
                created,
                db_path=db_path,
                api_key=api_key,
                model=model,
                llm_client=llm_client,
            )
        except Exception as exc:
            logger.warning(
                "Timeline extraction skipped for memory #%s: %s",
                created.id,
                exc,
            )

    return created


def get_memory_by_id(memory_id: int, db_path: Path | None = None) -> Memory | None:
    """Retrieve a single memory, its tags, and its extracted entities by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if row is None:
            return None

        tags_map = _fetch_tags_for_memories(conn, [memory_id])
        entities_map = _fetch_entities_for_memories(conn, [memory_id])
        return _row_to_memory(
            row,
            tags_map.get(memory_id, []),
            entities_map.get(memory_id, {}),
        )


def get_memories_by_ids(
    memory_ids: list[int], db_path: Path | None = None
) -> dict[int, Memory]:
    """Batch-retrieve multiple Memory records, tags, and entities by ID."""
    unique_ids = list(dict.fromkeys(int(mid) for mid in memory_ids))
    if not unique_ids:
        return {}

    placeholders = ",".join("?" for _ in unique_ids)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM memories WHERE id IN ({placeholders})",
            unique_ids,
        ).fetchall()
        found_ids = [int(row["id"]) for row in rows]
        tags_map = _fetch_tags_for_memories(conn, found_ids)
        entities_map = _fetch_entities_for_memories(conn, found_ids)
        return {
            int(row["id"]): _row_to_memory(
                row,
                tags_map.get(int(row["id"]), []),
                entities_map.get(int(row["id"]), {}),
            )
            for row in rows
        }


def list_all_tags(db_path: Path | None = None) -> list[str]:
    """Return all normalized tags currently associated with saved memories."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT tag_name FROM tags ORDER BY tag_name ASC"
        ).fetchall()
    return [row["tag_name"] for row in rows]


def list_memories(
    category: str | None = None,
    source_type: str | None = None,
    search_query: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    limit: int | None = None,
    tag: str | None = None,
    sort_order: str = "newest",
    db_path: Path | None = None,
) -> list[Memory]:
    """List saved memories with optional filters and newest/oldest sorting."""
    conditions: list[str] = []
    params: list[object] = []

    if category and category != "All":
        conditions.append("m.category = ?")
        params.append(category)

    if source_type and source_type != "All":
        conditions.append("m.source_type = ?")
        params.append(source_type)

    if tag and tag != "All":
        conditions.append(
            """
            EXISTS (
                SELECT 1
                FROM memory_tags mt
                JOIN tags t ON t.id = mt.tag_id
                WHERE mt.memory_id = m.id AND t.tag_name = ?
            )
            """
        )
        params.append(tag.strip().lower())

    if start_date is not None:
        conditions.append("substr(m.created_at, 1, 10) >= ?")
        params.append(start_date.isoformat())

    if end_date is not None:
        conditions.append("substr(m.created_at, 1, 10) <= ?")
        params.append(end_date.isoformat())

    if search_query and search_query.strip():
        like_term = f"%{search_query.strip()}%"
        conditions.append(
            """
            (
                m.title LIKE ?
                OR m.original_content LIKE ?
                OR m.extracted_text LIKE ?
                OR m.summary LIKE ?
                OR m.person LIKE ?
                OR EXISTS (
                    SELECT 1
                    FROM memory_tags mt
                    JOIN tags t ON t.id = mt.tag_id
                    WHERE mt.memory_id = m.id AND t.tag_name LIKE ?
                )
                OR EXISTS (
                    SELECT 1
                    FROM memory_entities me
                    WHERE me.memory_id = m.id AND me.entity_value LIKE ?
                )
            )
            """
        )
        params.extend([like_term] * 7)

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    order_dir = "ASC" if sort_order == "oldest" else "DESC"
    limit_clause = "LIMIT ?" if limit is not None and limit > 0 else ""
    if limit_clause:
        params.append(limit)

    query = f"""
        SELECT m.*
        FROM memories m
        {where_clause}
        ORDER BY m.created_at {order_dir}, m.id {order_dir}
        {limit_clause}
    """

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        memory_ids = [row["id"] for row in rows]
        tags_map = _fetch_tags_for_memories(conn, memory_ids)
        entities_map = _fetch_entities_for_memories(conn, memory_ids)
        return [
            _row_to_memory(
                row,
                tags_map.get(row["id"], []),
                entities_map.get(row["id"], {}),
            )
            for row in rows
        ]


def update_memory(
    memory_id: int,
    title: str,
    original_content: str,
    category: str,
    person: str = "",
    tags: str | list[str] | None = None,
    summary: str | None = None,
    extracted_text: str | None = None,
    entities: dict[str, list[str]] | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    sync_vector: bool = True,
    discover_connections: bool | None = None,
    extract_timeline: bool | None = None,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
) -> Memory | None:
    """Update an existing memory's fields, tags, and entities."""
    existing = get_memory_by_id(memory_id, db_path=db_path)
    if existing is None:
        return None

    cleaned_title = clean_whitespace(title)
    cleaned_content = clean_whitespace(original_content)

    if not cleaned_title:
        raise ValueError("Title cannot be empty.")
    if not cleaned_content:
        raise ValueError("Memory content cannot be empty.")

    cleaned_category = category.strip() if category and category.strip() else "Important Information"
    if cleaned_category not in DEFAULT_CATEGORIES:
        cleaned_category = "Important Information"

    cleaned_person = clean_whitespace(person)
    if existing.source_type == "text":
        cleaned_extracted = cleaned_content
    elif extracted_text is not None:
        cleaned_extracted = clean_whitespace(extracted_text)
    else:
        cleaned_extracted = existing.extracted_text
    cleaned_summary = (
        clean_whitespace(summary)
        if summary and summary.strip()
        else generate_fallback_summary(cleaned_extracted or cleaned_content)
    )
    parsed_tags = parse_tags(tags)
    final_entities = (
        validate_entities_dict(entities)
        if entities is not None
        else existing.entities
    )
    updated_at = _current_iso_timestamp()

    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE memories
            SET title = ?,
                original_content = ?,
                extracted_text = ?,
                summary = ?,
                category = ?,
                person = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                cleaned_title,
                cleaned_content,
                cleaned_extracted,
                cleaned_summary,
                cleaned_category,
                cleaned_person,
                updated_at,
                memory_id,
            ),
        )
        _sync_memory_tags(conn, memory_id, parsed_tags)
        _sync_memory_entities(conn, memory_id, final_entities)
        _upsert_memory_fts(
            conn=conn,
            memory_id=memory_id,
            title=cleaned_title,
            content=cleaned_extracted or cleaned_content,
            summary=cleaned_summary,
            person=cleaned_person,
            tags=parsed_tags,
            entities=final_entities,
        )

    updated = get_memory_by_id(memory_id, db_path=db_path)
    if updated is not None and _should_sync_vectors(sync_vector, db_path, chroma_dir):
        try:
            index_memory(updated, chroma_dir=chroma_dir, db_path=db_path, api_key=api_key)
        except Exception as exc:
            logger.warning("Failed to re-index memory #%s in vector store: %s", memory_id, exc)

    should_refresh_rel = (
        (config.CONNECTIONS_ENABLED and (llm_client is not None or db_path is None))
        if discover_connections is None
        else bool(discover_connections)
    )
    if updated is not None and should_refresh_rel:
        try:
            from services.connection_service import (
                clear_relationships_for_memory,
                discover_relationships_for_memory,
            )

            clear_relationships_for_memory(updated.id, db_path=db_path)
            discover_relationships_for_memory(
                updated,
                db_path=db_path,
                chroma_dir=chroma_dir,
                api_key=api_key,
                model=model,
                llm_client=llm_client,
            )
        except Exception as exc:
            logger.warning("Failed to refresh relationships for memory #%s: %s", memory_id, exc)

    should_refresh_timeline = (
        (config.TIMELINE_ENABLED and db_path is None)
        if extract_timeline is None
        else bool(extract_timeline)
    )
    if updated is not None and should_refresh_timeline:
        try:
            from services.timeline_service import extract_and_save_timeline_events

            extract_and_save_timeline_events(
                updated,
                db_path=db_path,
                api_key=api_key,
                model=model,
                llm_client=llm_client,
                replace_ai_events=True,
            )
        except Exception as exc:
            logger.warning("Failed to refresh timeline events for memory #%s: %s", memory_id, exc)

    return updated


def _cleanup_uploaded_file_from_record(
    original_content: str, uploads_dir: Path | None = None
) -> None:
    """Delete an associated uploaded file if it lives safely inside UPLOADS_DIR."""
    first_line = original_content.splitlines()[0].strip() if original_content else ""
    for prefix in ("Audio file: ", "Image file: ", "PDF file: "):
        if first_line.startswith(prefix):
            raw_ref = first_line[len(prefix) :].strip()
            # PDF records append " (N page(s))" after the path
            if prefix == "PDF file: " and raw_ref.endswith(")") and " (" in raw_ref:
                raw_ref = raw_ref.rsplit(" (", 1)[0].strip()

            base_uploads = (
                Path(uploads_dir) if uploads_dir is not None else config.UPLOADS_DIR
            ).resolve()
            candidate = Path(raw_ref)
            if not candidate.is_absolute():
                candidate = (config.BASE_DIR / candidate).resolve()
            else:
                candidate = candidate.resolve()

            if candidate.is_relative_to(base_uploads) and candidate.is_file():
                candidate.unlink(missing_ok=True)
            return


def delete_memory(
    memory_id: int,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    uploads_dir: Path | None = None,
    sync_vector: bool = True,
) -> bool:
    """Delete a memory by ID, remove unused tags, and clean up vectors and uploads."""
    with get_connection(db_path) as conn:
        existing_row = conn.execute(
            "SELECT source_type, original_content FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if existing_row is None:
            return False

        cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        if cursor.rowcount == 0:
            return False
        _delete_memory_fts(conn, memory_id)
        conn.execute(
            "DELETE FROM tags WHERE id NOT IN (SELECT DISTINCT tag_id FROM memory_tags)"
        )

    if _should_sync_vectors(sync_vector, db_path, chroma_dir):
        try:
            delete_memory_embeddings(memory_id, chroma_dir=chroma_dir, db_path=db_path)
        except Exception as exc:
            logger.warning("Failed to delete vectors for memory #%s: %s", memory_id, exc)

    if existing_row["source_type"] in {"audio", "image", "pdf"} and (
        uploads_dir is not None or db_path is None
    ):
        try:
            _cleanup_uploaded_file_from_record(
                existing_row["original_content"], uploads_dir=uploads_dir
            )
        except Exception as exc:
            logger.warning("Failed to remove upload file for memory #%s: %s", memory_id, exc)

    return True


def get_memory_stats(db_path: Path | None = None) -> dict[str, object]:
    """Compute real memory counts and category distribution from SQLite."""
    today_str = date.today().isoformat()

    with get_connection(db_path) as conn:
        total_memories = conn.execute(
            "SELECT COUNT(*) AS cnt FROM memories"
        ).fetchone()["cnt"]

        saved_today = conn.execute(
            "SELECT COUNT(*) AS cnt FROM memories WHERE substr(created_at, 1, 10) = ?",
            (today_str,),
        ).fetchone()["cnt"]

        source_rows = conn.execute(
            "SELECT source_type, COUNT(*) AS cnt FROM memories GROUP BY source_type"
        ).fetchall()
        by_source: dict[str, int] = {source: 0 for source in SOURCE_TYPES}
        for row in source_rows:
            by_source[row["source_type"]] = row["cnt"]

        category_rows = conn.execute(
            """
            SELECT category, COUNT(*) AS cnt
            FROM memories
            GROUP BY category
            ORDER BY cnt DESC, category ASC
            """
        ).fetchall()
        by_category: dict[str, int] = {
            row["category"]: row["cnt"] for row in category_rows
        }

    return {
        "total_memories": total_memories,
        "saved_today": saved_today,
        "by_source": by_source,
        "by_category": by_category,
    }


def get_memory_activity(
    days: int = 14, db_path: Path | None = None
) -> list[dict[str, object]]:
    """Return daily saved memory counts for the last N days from SQLite."""
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=max(1, days) - 1)

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS cnt
            FROM memories
            WHERE substr(created_at, 1, 10) >= ? AND substr(created_at, 1, 10) <= ?
            GROUP BY day
            ORDER BY day ASC
            """,
            (start_dt.isoformat(), end_dt.isoformat()),
        ).fetchall()

    counts_by_day = {row["day"]: int(row["cnt"]) for row in rows}
    activity: list[dict[str, object]] = []
    current = start_dt
    while current <= end_dt:
        iso_day = current.isoformat()
        activity.append({"date": iso_day, "count": counts_by_day.get(iso_day, 0)})
        current += timedelta(days=1)
    return activity


def generate_daily_summary(
    start_date: date | None = None,
    end_date: date | None = None,
    db_path: Path | None = None,
) -> dict[str, object]:
    """Build a strictly grounded local summary of memories saved on a date or range."""
    resolved_start = start_date if start_date is not None else date.today()
    resolved_end = end_date if end_date is not None else resolved_start
    if resolved_end < resolved_start:
        resolved_start, resolved_end = resolved_end, resolved_start

    memories = list_memories(
        start_date=resolved_start,
        end_date=resolved_end,
        db_path=db_path,
    )

    is_single_day = resolved_start == resolved_end
    if is_single_day:
        if resolved_start == date.today():
            period_label = f"Today ({resolved_start.strftime('%b %d, %Y')})"
        else:
            period_label = resolved_start.strftime("%b %d, %Y")
    else:
        period_label = (
            f"{resolved_start.strftime('%b %d, %Y')} – {resolved_end.strftime('%b %d, %Y')}"
        )

    if not memories:
        empty_msg = (
            f"No memories were saved on {period_label}."
            if is_single_day
            else f"No memories were saved between {period_label}."
        )
        return {
            "total": 0,
            "period_label": period_label,
            "headline": empty_msg,
            "memories": [],
            "grouped_by_category": {},
            "by_source": {source: 0 for source in SOURCE_TYPES},
        }

    grouped: dict[str, list[Memory]] = {}
    by_source: dict[str, int] = {source: 0 for source in SOURCE_TYPES}
    for mem in memories:
        grouped.setdefault(mem.category, []).append(mem)
        by_source[mem.source_type] = by_source.get(mem.source_type, 0) + 1

    cat_phrases = [
        f"{len(items)} {category}"
        for category, items in sorted(
            grouped.items(), key=lambda pair: (-len(pair[1]), pair[0])
        )
    ]
    if len(cat_phrases) == 1:
        breakdown = cat_phrases[0]
    elif len(cat_phrases) == 2:
        breakdown = f"{cat_phrases[0]} and {cat_phrases[1]}"
    else:
        breakdown = f"{', '.join(cat_phrases[:-1])}, and {cat_phrases[-1]}"

    noun = "memory" if len(memories) == 1 else "memories"
    headline = f"{period_label}: you saved {len(memories)} {noun} ({breakdown})."

    return {
        "total": len(memories),
        "period_label": period_label,
        "headline": headline,
        "memories": memories,
        "grouped_by_category": grouped,
        "by_source": by_source,
    }


def sync_sqlite_to_vector_store(
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
) -> dict[str, int]:
    """Index only SQLite memories not yet present in ChromaDB."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT id FROM memories").fetchall()
    sqlite_ids = [int(row["id"]) for row in rows]

    indexed_ids = get_indexed_memory_ids(chroma_dir, db_path=db_path)
    missing_ids = [mid for mid in sqlite_ids if mid not in indexed_ids]
    if not missing_ids:
        return {
            "newly_indexed": 0,
            "chunks_added": 0,
            "already_indexed": len(sqlite_ids),
        }

    chunks_added = 0
    newly_indexed = 0
    for mid in missing_ids:
        mem = get_memory_by_id(mid, db_path=db_path)
        if mem is not None:
            chunks_added += index_memory(mem, chroma_dir=chroma_dir, db_path=db_path)
            newly_indexed += 1

    return {
        "newly_indexed": newly_indexed,
        "chunks_added": chunks_added,
        "already_indexed": len(sqlite_ids) - newly_indexed,
    }


def backfill_smart_metadata(
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    overwrite_existing_tags: bool = False,
    overwrite_existing_summaries: bool = False,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
    sync_vector: bool = True,
) -> dict[str, int]:
    """Safely generate missing summaries, tags, and entities for existing saved memories."""
    memories = list_memories(db_path=db_path)
    existing_vocab = list_all_tags(db_path=db_path)
    updated_count = 0
    skipped_count = 0
    error_count = 0

    for mem in memories:
        content = mem.extracted_text or mem.original_content
        fallback_sum = generate_fallback_summary(content)
        needs_summary = (
            overwrite_existing_summaries
            or not mem.summary.strip()
            or mem.summary.strip() == fallback_sum
        )
        needs_tags = overwrite_existing_tags or not mem.tags
        needs_entities = not mem.entities

        if not (needs_summary or needs_tags or needs_entities):
            skipped_count += 1
            continue

        ai_result = enrich_memory_content(
            title=mem.title,
            content=content,
            category=mem.category,
            person=mem.person,
            source_type=mem.source_type,
            existing_tags=existing_vocab,
            api_key=api_key,
            model=model,
            client=llm_client,
        )
        if not ai_result.get("enriched"):
            error_count += 1
            continue

        new_summary = (
            str(ai_result["summary"])
            if (needs_summary and ai_result.get("summary"))
            else mem.summary
        )
        if mem.tags and not overwrite_existing_tags:
            new_tags = mem.tags
        elif mem.tags and overwrite_existing_tags:
            new_tags = parse_tags(list(mem.tags) + list(ai_result.get("tags") or []))[
                : max(len(mem.tags), config.SMART_AUTO_TAG_MAX)
            ]
        else:
            new_tags = parse_tags(ai_result.get("tags") or [])[: config.SMART_AUTO_TAG_MAX]

        new_entities = (
            validate_entities_dict(ai_result.get("entities") or {})
            if needs_entities
            else mem.entities
        )

        updated_at = _current_iso_timestamp()
        with get_connection(db_path) as conn:
            conn.execute(
                "UPDATE memories SET summary = ?, updated_at = ? WHERE id = ?",
                (new_summary, updated_at, mem.id),
            )
            _sync_memory_tags(conn, mem.id, new_tags)
            _sync_memory_entities(conn, mem.id, new_entities)
            _upsert_memory_fts(
                conn=conn,
                memory_id=mem.id,
                title=mem.title,
                content=content,
                summary=new_summary,
                person=mem.person,
                tags=new_tags,
                entities=new_entities,
            )

        refreshed = get_memory_by_id(mem.id, db_path=db_path)
        if refreshed is not None and _should_sync_vectors(sync_vector, db_path, chroma_dir):
            try:
                index_memory(refreshed, chroma_dir=chroma_dir, db_path=db_path, api_key=api_key)
            except Exception as exc:
                logger.warning("Failed to re-index memory #%s during backfill: %s", mem.id, exc)

        if refreshed is not None and config.CONNECTIONS_ENABLED:
            try:
                from services.connection_service import discover_relationships_for_memory

                discover_relationships_for_memory(
                    refreshed,
                    db_path=db_path,
                    chroma_dir=chroma_dir,
                    api_key=api_key,
                    model=model,
                    llm_client=llm_client,
                )
            except Exception as exc:
                logger.warning("Connection discovery skipped during backfill for #%s: %s", mem.id, exc)

        for t in new_tags:
            if t not in existing_vocab:
                existing_vocab.append(t)
        updated_count += 1

    return {
        "total": len(memories),
        "updated": updated_count,
        "skipped": skipped_count,
        "errors": error_count,
    }


def search_memories_semantic(
    query: str,
    top_k: int = 5,
    category: str | None = None,
    source_type: str | None = None,
    min_score: float = 0.0,
    start_date: date | None = None,
    end_date: date | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run semantic search in ChromaDB and hydrate matching SQLite Memory records."""
    # Ensure any previously unindexed memories (e.g. from Phase 1) are embedded first
    sync_sqlite_to_vector_store(db_path=db_path, chroma_dir=chroma_dir)

    raw_hits = semantic_search(
        query=query,
        top_k=max(top_k * 2, top_k) if (start_date or end_date) else top_k,
        category=category,
        source_type=source_type,
        min_score=min_score,
        chroma_dir=chroma_dir,
        db_path=db_path,
    )

    results: list[dict[str, Any]] = []
    for hit in raw_hits:
        memory = get_memory_by_id(hit["memory_id"], db_path=db_path)
        if memory is None:
            continue

        mem_date_str = memory.created_at[:10]
        if start_date is not None and mem_date_str < start_date.isoformat():
            continue
        if end_date is not None and mem_date_str > end_date.isoformat():
            continue

        results.append(
            {
                "memory": memory,
                "score": hit["score"],
                "matched_text": hit["matched_text"],
            }
        )
        if len(results) >= top_k:
            break

    return results
