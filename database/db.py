"""SQLite connection helper, schema initialization, and FTS5 index setup."""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
from utils.config import DATABASE_PATH

logger = logging.getLogger(__name__)


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary access and foreign keys enabled."""
    target_path = Path(db_path) if db_path is not None else DATABASE_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def is_fts5_available(conn: sqlite3.Connection | None = None) -> bool:
    """Return True if the active SQLite build supports FTS5 full-text search."""
    try:
        if conn is not None:
            rows = conn.execute("PRAGMA compile_options").fetchall()
            return any("FTS5" in row[0] for row in rows)
        with get_connection(Path(":memory:")) as mem_conn:
            rows = mem_conn.execute("PRAGMA compile_options").fetchall()
            return any("FTS5" in row[0] for row in rows)
    except sqlite3.Error:
        return False


def _sync_existing_memories_to_fts(conn: sqlite3.Connection) -> None:
    """Index existing SQLite memories missing from memories_fts without altering memories."""
    missing_rows = conn.execute(
        """
        SELECT m.id, m.title, m.original_content, m.extracted_text, m.summary, m.person
        FROM memories m
        WHERE m.id NOT IN (SELECT rowid FROM memories_fts)
        """
    ).fetchall()
    if not missing_rows:
        return

    missing_ids = [int(r["id"]) for r in missing_rows]
    placeholders = ",".join("?" for _ in missing_ids)
    tag_rows = conn.execute(
        f"""
        SELECT mt.memory_id, t.tag_name
        FROM memory_tags mt
        JOIN tags t ON t.id = mt.tag_id
        WHERE mt.memory_id IN ({placeholders})
        ORDER BY t.tag_name ASC
        """,
        missing_ids,
    ).fetchall()
    tags_by_id: dict[int, list[str]] = {mid: [] for mid in missing_ids}
    for trow in tag_rows:
        tags_by_id[int(trow["memory_id"])].append(trow["tag_name"])

    entity_rows = conn.execute(
        f"""
        SELECT memory_id, entity_value
        FROM memory_entities
        WHERE memory_id IN ({placeholders})
        ORDER BY entity_type ASC, entity_value ASC
        """,
        missing_ids,
    ).fetchall()
    entities_by_id: dict[int, list[str]] = {mid: [] for mid in missing_ids}
    for erow in entity_rows:
        entities_by_id[int(erow["memory_id"])].append(erow["entity_value"])

    for row in missing_rows:
        mid = int(row["id"])
        body_text = row["extracted_text"] or row["original_content"]
        conn.execute(
            """
            INSERT INTO memories_fts (rowid, title, content, summary, person, tags, entities)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mid,
                row["title"],
                body_text,
                row["summary"],
                row["person"],
                ", ".join(tags_by_id.get(mid, [])),
                ", ".join(dict.fromkeys(entities_by_id.get(mid, []))),
            ),
        )


def _migrate_legacy_chat_history(conn: sqlite3.Connection) -> None:
    """Attach any pre-existing ungrouped chat_history rows to a single preserved conversation."""
    legacy_rows = conn.execute(
        """
        SELECT id, question, created_at
        FROM chat_history
        WHERE conversation_id IS NULL
        ORDER BY id ASC
        """
    ).fetchall()
    if not legacy_rows:
        return

    first_q = " ".join(str(legacy_rows[0]["question"]).split())
    title = (first_q[:45].rstrip() + "...") if len(first_q) > 48 else (first_q or "Previous Chat")
    created_at = str(legacy_rows[0]["created_at"])
    updated_at = str(legacy_rows[-1]["created_at"])

    cursor = conn.execute(
        """
        INSERT INTO conversations (title, created_at, updated_at)
        VALUES (?, ?, ?)
        """,
        (title, created_at, updated_at),
    )
    conv_id = int(cursor.lastrowid)
    conn.execute(
        "UPDATE chat_history SET conversation_id = ? WHERE conversation_id IS NULL",
        (conv_id,),
    )


def init_db(db_path: Path | None = None) -> None:
    """Create all required tables, indexes, and FTS5 virtual table if missing."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL CHECK (length(trim(title)) > 0),
                original_content TEXT NOT NULL CHECK (length(trim(original_content)) > 0),
                extracted_text TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'Important Information',
                person TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL DEFAULT 'text'
                    CHECK (source_type IN ('text', 'audio', 'image', 'pdf')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tag_name TEXT NOT NULL UNIQUE CHECK (length(trim(tag_name)) > 0)
            );

            CREATE TABLE IF NOT EXISTS memory_tags (
                memory_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL,
                PRIMARY KEY (memory_id, tag_id),
                FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY (tag_id) REFERENCES tags(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS memory_entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                entity_type TEXT NOT NULL
                    CHECK (entity_type IN (
                        'people', 'organizations', 'places',
                        'technologies', 'courses', 'projects', 'dates'
                    )),
                entity_value TEXT NOT NULL CHECK (length(trim(entity_value)) > 0),
                UNIQUE(memory_id, entity_type, entity_value),
                FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS memory_merge_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_memory_id INTEGER NOT NULL,
                merged_title TEXT NOT NULL,
                added_content TEXT NOT NULL,
                added_source_type TEXT NOT NULL DEFAULT 'text',
                merged_summary TEXT NOT NULL DEFAULT '',
                merged_at TEXT NOT NULL,
                FOREIGN KEY (target_memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS memory_relationships (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_memory_id INTEGER NOT NULL,
                target_memory_id INTEGER NOT NULL,
                relationship_type TEXT NOT NULL
                    CHECK (relationship_type IN (
                        'Related to', 'Learned from', 'Used in',
                        'Recommended by', 'Part of', 'Associated with', 'Follow-up to'
                    )),
                explanation TEXT NOT NULL CHECK (length(trim(explanation)) > 0),
                confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                CHECK (source_memory_id != target_memory_id),
                UNIQUE (source_memory_id, target_memory_id, relationship_type),
                FOREIGN KEY (source_memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY (target_memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS timeline_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                event_title TEXT NOT NULL CHECK (length(trim(event_title)) > 0),
                event_description TEXT NOT NULL DEFAULT '',
                event_date TEXT NOT NULL DEFAULT '',
                date_precision TEXT NOT NULL DEFAULT 'unknown'
                    CHECK (date_precision IN ('exact', 'month', 'year', 'unknown')),
                event_category TEXT NOT NULL DEFAULT 'Event',
                entities_json TEXT NOT NULL DEFAULT '[]',
                is_manual INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (memory_id, event_title, event_date, date_precision),
                FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS knowledge_graph_nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                node_key TEXT NOT NULL UNIQUE,
                node_type TEXT NOT NULL
                    CHECK (node_type IN (
                        'memory', 'person', 'organization', 'technology',
                        'course', 'project', 'place', 'timeline_event'
                    )),
                label TEXT NOT NULL CHECK (length(trim(label)) > 0),
                memory_id INTEGER,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS knowledge_graph_edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_node_key TEXT NOT NULL,
                target_node_key TEXT NOT NULL,
                edge_type TEXT NOT NULL CHECK (length(trim(edge_type)) > 0),
                label TEXT NOT NULL CHECK (length(trim(label)) > 0),
                confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
                is_direct INTEGER NOT NULL DEFAULT 1,
                source_memory_id INTEGER,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                UNIQUE (source_node_key, target_node_key, edge_type),
                FOREIGN KEY (source_memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL CHECK (length(trim(title)) > 0),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER REFERENCES conversations(id) ON DELETE CASCADE,
                question TEXT NOT NULL CHECK (length(trim(question)) > 0),
                answer TEXT NOT NULL CHECK (length(trim(answer)) > 0),
                created_at TEXT NOT NULL
            );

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
            );

            CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
            CREATE INDEX IF NOT EXISTS idx_memories_source_type ON memories(source_type);
            CREATE INDEX IF NOT EXISTS idx_memories_person ON memories(person);
            CREATE INDEX IF NOT EXISTS idx_memory_tags_tag_id ON memory_tags(tag_id);
            CREATE INDEX IF NOT EXISTS idx_memory_entities_memory_id ON memory_entities(memory_id);
            CREATE INDEX IF NOT EXISTS idx_memory_entities_value ON memory_entities(entity_value);
            CREATE INDEX IF NOT EXISTS idx_merge_history_target_id ON memory_merge_history(target_memory_id, id DESC);
            CREATE INDEX IF NOT EXISTS idx_mem_rel_source ON memory_relationships(source_memory_id);
            CREATE INDEX IF NOT EXISTS idx_mem_rel_target ON memory_relationships(target_memory_id);
            CREATE INDEX IF NOT EXISTS idx_timeline_events_memory_id ON timeline_events(memory_id);
            CREATE INDEX IF NOT EXISTS idx_timeline_events_date ON timeline_events(event_date, id);
            CREATE INDEX IF NOT EXISTS idx_timeline_events_category ON timeline_events(event_category);
            CREATE INDEX IF NOT EXISTS idx_memory_entities_type_value ON memory_entities(entity_type, entity_value);
            CREATE INDEX IF NOT EXISTS idx_kg_nodes_type ON knowledge_graph_nodes(node_type);
            CREATE INDEX IF NOT EXISTS idx_kg_nodes_memory_id ON knowledge_graph_nodes(memory_id);
            CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON knowledge_graph_edges(source_node_key);
            CREATE INDEX IF NOT EXISTS idx_kg_edges_target ON knowledge_graph_edges(target_node_key);
            CREATE INDEX IF NOT EXISTS idx_kg_edges_type ON knowledge_graph_edges(edge_type);
            CREATE INDEX IF NOT EXISTS idx_kg_edges_memory ON knowledge_graph_edges(source_memory_id);
            CREATE INDEX IF NOT EXISTS idx_conversations_updated_at ON conversations(updated_at DESC, id DESC);
            CREATE INDEX IF NOT EXISTS idx_memory_vectors_memory_id ON memory_vectors(memory_id);
            """
        )

        # Safe additive migration for pre-existing chat_history tables
        chat_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(chat_history)").fetchall()
        }
        if "conversation_id" not in chat_cols:
            conn.execute(
                "ALTER TABLE chat_history ADD COLUMN conversation_id INTEGER REFERENCES conversations(id) ON DELETE CASCADE"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_history_conversation_id ON chat_history(conversation_id, id)"
        )
        _migrate_legacy_chat_history(conn)

        if is_fts5_available(conn):
            fts_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories_fts'"
            ).fetchone()
            if fts_exists is not None:
                fts_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(memories_fts)").fetchall()
                }
                if "entities" not in fts_cols:
                    # Upgrade derived FTS5 index safely without touching memories table
                    conn.execute("DROP TABLE IF EXISTS memories_fts")

            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    title,
                    content,
                    summary,
                    person,
                    tags,
                    entities,
                    tokenize='unicode61'
                )
                """
            )
            _sync_existing_memories_to_fts(conn)
        else:
            logger.warning("SQLite FTS5 is unavailable; keyword search will use LIKE fallback.")
