"""Timeline event extraction, validation, CRUD, and personal history queries (Phase 7 Update 4)."""

from __future__ import annotations

from calendar import month_abbr, month_name
from datetime import date, datetime
import json
import logging
from pathlib import Path
import re
from typing import Any

from google.genai import types

from database.db import get_connection
from database.models import Memory, TimelineEvent
from services.llm_service import _classify_gemini_error, _create_client
from services.smart_memory_service import _extract_json_object, flatten_entities
from utils import config
from utils.helpers import clean_whitespace, format_timestamp, truncate_text

logger = logging.getLogger(__name__)

_MONTH_LOOKUP: dict[str, int] = {}
for _m in range(1, 13):
    _MONTH_LOOKUP[month_name[_m].lower()] = _m
    _MONTH_LOOKUP[month_abbr[_m].lower()] = _m
_MONTH_LOOKUP["sept"] = 9

_CATEGORY_ALIASES: dict[str, str] = {
    "learning": "Learning",
    "learn": "Learning",
    "study": "Learning",
    "studied": "Learning",
    "education": "Learning",
    "skill": "Learning",
    "project": "Project",
    "projects": "Project",
    "build": "Project",
    "work": "Project",
    "course": "Course",
    "courses": "Course",
    "class": "Course",
    "workshop": "Course",
    "certification": "Course",
    "career": "Career",
    "job": "Career",
    "interview": "Career",
    "recommendation": "Recommendation",
    "recommended": "Recommendation",
    "tip": "Recommendation",
    "book": "Recommendation",
    "milestone": "Milestone",
    "achievement": "Milestone",
    "launch": "Milestone",
    "award": "Milestone",
    "travel": "Travel",
    "trip": "Travel",
    "health": "Health",
    "fitness": "Health",
    "personal": "Personal",
    "family": "Personal",
    "friends": "Personal",
    "event": "Event",
    "meeting": "Event",
}

_RELATIVE_DATE_TOKENS: tuple[str, ...] = (
    "today",
    "yesterday",
    "tomorrow",
    "tonight",
    "last week",
    "this week",
    "next week",
    "last month",
    "this month",
    "next month",
    "last year",
    "this year",
    "next year",
    "recently",
    "earlier",
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "unclear",
    "unspecified",
    "not specified",
)

TIMELINE_SYSTEM_PROMPT = """You extract structured historical timeline events from ONE personal memory note.

Rules you MUST follow:
1. Rely STRICTLY on the single memory note provided below. NEVER invent events, dates, people, courses, or projects.
2. NEVER assume when the note was written/saved is the event date.
3. Extract dates ONLY when explicitly mentioned in the text:
   - Exact day + month + year (e.g., "March 15, 2025" or "2025-03-15") -> event_date: "YYYY-MM-DD", date_precision: "exact"
   - Month + year only (e.g., "March 2025" or "2025-03") -> event_date: "YYYY-MM", date_precision: "month"
   - Year only (e.g., "in 2024") -> event_date: "YYYY", date_precision: "year"
   - Relative/unclear/missing year or no date (e.g., "last month", "May 20", "recently", or no date) -> event_date: "", date_precision: "unknown"
4. Support multiple distinct events within one memory if several historical events happened.
5. Valid event_category values:
   "Learning", "Project", "Course", "Career", "Recommendation", "Milestone", "Travel", "Health", "Personal", "Event"
6. Output valid raw JSON ONLY matching:
{
  "events": [
    {
      "event_title": "Concise factual title (3-10 words)",
      "event_description": "1 concise sentence describing what happened strictly from the memory.",
      "event_date": "",
      "date_precision": "unknown",
      "event_category": "Learning",
      "entities": ["Entity1", "Entity2"]
    }
  ]
}
If no meaningful historical event is described, return {"events": []}.
"""


def _current_iso_timestamp() -> str:
    """Return local ISO-8601 timestamp."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normalize_event_category(raw_category: Any) -> str:
    """Normalize an event category onto config.TIMELINE_CATEGORIES."""
    if not isinstance(raw_category, str) or not raw_category.strip():
        return "Event"
    cleaned = " ".join(clean_whitespace(raw_category).split())
    lowered = cleaned.lower()
    if lowered in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[lowered]
    for valid in config.TIMELINE_CATEGORIES:
        if valid.lower() == lowered:
            return valid
    return "Event"


def _source_mentions_day(source_lower: str, day: int) -> bool:
    """Return True if an integer calendar day appears as a standalone token in source text."""
    return bool(re.search(rf"(?<!\d)0?{day}(?!\d)", source_lower))


def _source_mentions_month(source_lower: str, month: int) -> bool:
    """Return True if a month name, abbreviation, or 2-digit number appears in source text."""
    m_full = month_name[month].lower()
    m_abbr = month_abbr[month].lower()
    if m_full in source_lower or re.search(rf"\b{re.escape(m_abbr)}\b", source_lower):
        return True
    if re.search(rf"[-/\.](?:0?{month})(?:[-/\.\b]|$)", source_lower):
        return True
    return False


def _ground_date_against_source(
    event_date: str,
    precision: str,
    source_text: str,
) -> tuple[str, str]:
    """Verify AI-extracted date tokens actually exist in the memory text so dates are never invented."""
    if not event_date or precision == "unknown" or not source_text.strip():
        return event_date, precision

    source_lower = source_text.lower()
    year_str = event_date[:4]
    if not re.search(rf"\b{re.escape(year_str)}\b", source_lower):
        # Year is absent from the memory (for example hallucinated or copied from today/saved year)
        return "", "unknown"

    if precision == "month":
        month_num = int(event_date[5:7])
        if _source_mentions_month(source_lower, month_num):
            return event_date, "month"
        return year_str, "year"

    if precision == "exact":
        month_num = int(event_date[5:7])
        day_num = int(event_date[8:10])
        if not _source_mentions_month(source_lower, month_num):
            return year_str, "year"
        if not _source_mentions_day(source_lower, day_num):
            return f"{year_str}-{month_num:02d}", "month"
        return event_date, "exact"

    return event_date, precision


def normalize_event_date(
    raw_date: Any,
    raw_precision: Any = None,
    *,
    strict: bool = False,
    source_text: str = "",
) -> tuple[str, str]:
    """Parse and validate explicit dates at exact/month/year precision without ever inventing dates."""
    if raw_date is None:
        return "", "unknown"
    text = " ".join(clean_whitespace(str(raw_date)).split())
    if not text:
        return "", "unknown"

    lowered = text.lower().strip(". ")
    if lowered in _RELATIVE_DATE_TOKENS or any(
        tok in lowered for tok in ("last month", "last week", "last year", "yesterday", "today")
    ):
        return "", "unknown"

    parsed_date = ""
    precision = "unknown"

    # 1. Exact ISO / slash YYYY-MM-DD or YYYY/MM/DD
    m_exact_iso = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m_exact_iso:
        y, mo, d = int(m_exact_iso.group(1)), int(m_exact_iso.group(2)), int(m_exact_iso.group(3))
        try:
            date(y, mo, d)
        except ValueError:
            if strict:
                raise ValueError(f"Invalid calendar date '{text}'.")
            return "", "unknown"
        if 1900 <= y <= 2100:
            parsed_date, precision = f"{y:04d}-{mo:02d}-{d:02d}", "exact"

    # 2. Month name + Day + Year (e.g. "March 15, 2025" or "15 March 2025")
    if not parsed_date:
        m_mdy = re.fullmatch(
            r"([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})",
            text,
        )
        m_dmy = re.fullmatch(
            r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\.?,?\s+(\d{4})",
            text,
        )
        if m_mdy:
            mo = _MONTH_LOOKUP.get(m_mdy.group(1).lower())
            d, y = int(m_mdy.group(2)), int(m_mdy.group(3))
            if mo and 1900 <= y <= 2100:
                try:
                    date(y, mo, d)
                    parsed_date, precision = f"{y:04d}-{mo:02d}-{d:02d}", "exact"
                except ValueError:
                    if strict:
                        raise ValueError(f"Invalid calendar date '{text}'.")
        elif m_dmy:
            d = int(m_dmy.group(1))
            mo = _MONTH_LOOKUP.get(m_dmy.group(2).lower())
            y = int(m_dmy.group(3))
            if mo and 1900 <= y <= 2100:
                try:
                    date(y, mo, d)
                    parsed_date, precision = f"{y:04d}-{mo:02d}-{d:02d}", "exact"
                except ValueError:
                    if strict:
                        raise ValueError(f"Invalid calendar date '{text}'.")

    # 3. Month YYYY-MM or YYYY/MM
    if not parsed_date:
        m_ym = re.fullmatch(r"(\d{4})[-/](\d{1,2})", text)
        if m_ym:
            y, mo = int(m_ym.group(1)), int(m_ym.group(2))
            if 1900 <= y <= 2100 and 1 <= mo <= 12:
                parsed_date, precision = f"{y:04d}-{mo:02d}", "month"
            elif strict:
                raise ValueError(f"Invalid year-month date '{text}'.")

    # 4. Month Name + Year (e.g. "March 2025")
    if not parsed_date:
        m_my = re.fullmatch(r"([A-Za-z]+)\.?,?\s+(\d{4})", text)
        if m_my:
            mo = _MONTH_LOOKUP.get(m_my.group(1).lower())
            y = int(m_my.group(2))
            if mo and 1900 <= y <= 2100:
                parsed_date, precision = f"{y:04d}-{mo:02d}", "month"

    # 5. Year only YYYY
    if not parsed_date:
        m_y = re.fullmatch(r"(\d{4})", text)
        if m_y:
            y = int(m_y.group(1))
            if 1900 <= y <= 2100:
                parsed_date, precision = f"{y:04d}", "year"
            elif strict:
                raise ValueError(f"Year out of supported range '{text}'.")

    if not parsed_date:
        if strict:
            raise ValueError(
                f"Unsupported date '{text}'. Use YYYY-MM-DD, YYYY-MM, YYYY, Month YYYY, or leave empty."
            )
        return "", "unknown"

    # Respect explicitly downgraded precision if caller specified month/year
    if isinstance(raw_precision, str):
        p_norm = raw_precision.strip().lower()
        if p_norm == "month" and precision == "exact":
            parsed_date = parsed_date[:7]
            precision = "month"
        elif p_norm == "year" and precision in {"exact", "month"}:
            parsed_date = parsed_date[:4]
            precision = "year"

    if source_text:
        parsed_date, precision = _ground_date_against_source(parsed_date, precision, source_text)

    return parsed_date, precision


def format_event_date_label(event_date: str, date_precision: str) -> str:
    """Format an explicit or unknown event date clearly for UI and RAG context."""
    prec = (date_precision or "unknown").strip().lower()
    val = (event_date or "").strip()
    if prec == "exact" and len(val) == 10:
        try:
            dt = date.fromisoformat(val)
            return f"{dt.strftime('%b %d, %Y')} (Exact date)"
        except ValueError:
            pass
    if prec == "month" and len(val) == 7:
        try:
            y, mo = int(val[:4]), int(val[5:7])
            dt = date(y, mo, 1)
            return f"{dt.strftime('%b %Y')} (Month)"
        except ValueError:
            pass
    if prec == "year" and len(val) == 4:
        return f"{val} (Year)"
    return "Event date unknown"


def _normalize_entities_list(raw_entities: Any) -> list[str]:
    """Clean and deduplicate an event-level entities list."""
    if isinstance(raw_entities, str):
        items = [part.strip() for part in raw_entities.split(",") if part.strip()]
    elif isinstance(raw_entities, (list, tuple)):
        items = [str(item) for item in raw_entities if isinstance(item, str)]
    else:
        return []

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        norm = " ".join(clean_whitespace(item).split())
        if not norm or len(norm) > 80:
            continue
        low = norm.lower()
        if low not in seen:
            seen.add(low)
            cleaned.append(norm)
        if len(cleaned) >= 12:
            break
    return cleaned


def _row_to_timeline_event(row: Any) -> TimelineEvent:
    """Convert a SQLite row into a TimelineEvent dataclass."""
    try:
        raw_entities = json.loads(row["entities_json"] or "[]")
    except (json.JSONDecodeError, TypeError):
        raw_entities = []
    return TimelineEvent(
        id=int(row["id"]),
        memory_id=int(row["memory_id"]),
        event_title=str(row["event_title"]),
        event_description=str(row["event_description"] or ""),
        event_date=str(row["event_date"] or ""),
        date_precision=str(row["date_precision"] or "unknown"),
        event_category=str(row["event_category"] or "Event"),
        entities=_normalize_entities_list(raw_entities),
        created_at=str(row["created_at"] or ""),
        updated_at=str(row["updated_at"] or ""),
        is_manual=bool(row["is_manual"]),
    )


def create_timeline_event(
    memory_id: int,
    event_title: str,
    event_description: str = "",
    event_date: str = "",
    date_precision: str | None = None,
    event_category: str = "Event",
    entities: list[str] | str | None = None,
    *,
    is_manual: bool = True,
    strict_date: bool = True,
    db_path: Path | None = None,
) -> TimelineEvent:
    """Validate and create (or update if duplicate) a timeline event linked to a memory."""
    cleaned_title = truncate_text(" ".join(clean_whitespace(event_title).split()), max_chars=120)
    if not cleaned_title:
        raise ValueError("Event title cannot be empty.")

    cleaned_desc = truncate_text(
        " ".join(clean_whitespace(event_description).split()), max_chars=360
    )
    norm_date, norm_prec = normalize_event_date(
        event_date, date_precision, strict=strict_date
    )
    norm_cat = normalize_event_category(event_category)
    norm_entities = _normalize_entities_list(entities)
    entities_json = json.dumps(norm_entities)
    now_iso = _current_iso_timestamp()

    with get_connection(db_path) as conn:
        mem_exists = conn.execute(
            "SELECT id FROM memories WHERE id = ?",
            (int(memory_id),),
        ).fetchone()
        if mem_exists is None:
            raise ValueError(f"Memory #{memory_id} was not found.")

        existing = conn.execute(
            """
            SELECT * FROM timeline_events
            WHERE memory_id = ?
              AND lower(trim(event_title)) = lower(trim(?))
              AND event_date = ?
              AND date_precision = ?
            LIMIT 1
            """,
            (int(memory_id), cleaned_title, norm_date, norm_prec),
        ).fetchone()

        if existing is not None:
            existing_entities = _normalize_entities_list(
                json.loads(existing["entities_json"] or "[]")
            )
            merged_entities = _normalize_entities_list(existing_entities + norm_entities)
            merged_desc = cleaned_desc or existing["event_description"]
            conn.execute(
                """
                UPDATE timeline_events
                SET event_description = ?, event_category = ?, entities_json = ?,
                    updated_at = ?, is_manual = CASE WHEN is_manual = 1 THEN 1 ELSE ? END
                WHERE id = ?
                """,
                (
                    merged_desc,
                    norm_cat,
                    json.dumps(merged_entities),
                    now_iso,
                    1 if is_manual else 0,
                    int(existing["id"]),
                ),
            )
            refreshed = conn.execute(
                "SELECT * FROM timeline_events WHERE id = ?",
                (int(existing["id"]),),
            ).fetchone()
            return _row_to_timeline_event(refreshed)

        cursor = conn.execute(
            """
            INSERT INTO timeline_events (
                memory_id, event_title, event_description, event_date, date_precision,
                event_category, entities_json, is_manual, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(memory_id),
                cleaned_title,
                cleaned_desc,
                norm_date,
                norm_prec,
                norm_cat,
                entities_json,
                1 if is_manual else 0,
                now_iso,
                now_iso,
            ),
        )
        row = conn.execute(
            "SELECT * FROM timeline_events WHERE id = ?",
            (int(cursor.lastrowid),),
        ).fetchone()

    return _row_to_timeline_event(row)


def update_timeline_event(
    event_id: int,
    event_title: str,
    event_description: str = "",
    event_date: str = "",
    date_precision: str | None = None,
    event_category: str = "Event",
    entities: list[str] | str | None = None,
    *,
    strict_date: bool = True,
    db_path: Path | None = None,
) -> TimelineEvent | None:
    """Update an existing timeline event safely."""
    cleaned_title = truncate_text(" ".join(clean_whitespace(event_title).split()), max_chars=120)
    if not cleaned_title:
        raise ValueError("Event title cannot be empty.")

    cleaned_desc = truncate_text(
        " ".join(clean_whitespace(event_description).split()), max_chars=360
    )
    norm_date, norm_prec = normalize_event_date(
        event_date, date_precision, strict=strict_date
    )
    norm_cat = normalize_event_category(event_category)
    norm_entities = _normalize_entities_list(entities)
    now_iso = _current_iso_timestamp()

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM timeline_events WHERE id = ?",
            (int(event_id),),
        ).fetchone()
        if existing is None:
            return None

        duplicate = conn.execute(
            """
            SELECT id FROM timeline_events
            WHERE id != ?
              AND memory_id = ?
              AND lower(trim(event_title)) = lower(trim(?))
              AND event_date = ?
              AND date_precision = ?
            LIMIT 1
            """,
            (int(event_id), int(existing["memory_id"]), cleaned_title, norm_date, norm_prec),
        ).fetchone()
        if duplicate is not None:
            raise ValueError("Another timeline event with the same title and date already exists for this memory.")

        conn.execute(
            """
            UPDATE timeline_events
            SET event_title = ?, event_description = ?, event_date = ?,
                date_precision = ?, event_category = ?, entities_json = ?,
                is_manual = 1, updated_at = ?
            WHERE id = ?
            """,
            (
                cleaned_title,
                cleaned_desc,
                norm_date,
                norm_prec,
                norm_cat,
                json.dumps(norm_entities),
                now_iso,
                int(event_id),
            ),
        )
        row = conn.execute(
            "SELECT * FROM timeline_events WHERE id = ?",
            (int(event_id),),
        ).fetchone()
    return _row_to_timeline_event(row) if row is not None else None


def delete_timeline_event(event_id: int, db_path: Path | None = None) -> bool:
    """Delete a single timeline event by ID."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM timeline_events WHERE id = ?",
            (int(event_id),),
        )
        return int(cursor.rowcount) > 0


def delete_timeline_events_for_memory(
    memory_id: int,
    *,
    preserve_manual: bool = False,
    db_path: Path | None = None,
) -> int:
    """Remove timeline events for a memory (optionally keeping manual events)."""
    with get_connection(db_path) as conn:
        if preserve_manual:
            cursor = conn.execute(
                "DELETE FROM timeline_events WHERE memory_id = ? AND is_manual = 0",
                (int(memory_id),),
            )
        else:
            cursor = conn.execute(
                "DELETE FROM timeline_events WHERE memory_id = ?",
                (int(memory_id),),
            )
        return int(cursor.rowcount)


def get_timeline_event_by_id(
    event_id: int,
    db_path: Path | None = None,
) -> TimelineEvent | None:
    """Retrieve one timeline event by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM timeline_events WHERE id = ?",
            (int(event_id),),
        ).fetchone()
    return _row_to_timeline_event(row) if row is not None else None


def get_timeline_events_for_memory(
    memory_id: int,
    db_path: Path | None = None,
) -> list[TimelineEvent]:
    """Return all timeline events linked to one memory, dated chronologically first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM timeline_events WHERE memory_id = ? ORDER BY id ASC",
            (int(memory_id),),
        ).fetchall()
    events = [_row_to_timeline_event(r) for r in rows]
    events.sort(key=lambda e: _event_sort_key(e, memory_created="", sort_order="oldest"))
    return events


def _event_sort_key(
    event: TimelineEvent,
    *,
    memory_created: str,
    sort_order: str,
) -> tuple[Any, ...]:
    """Chronological sort key separating known dates cleanly from unknown dates."""
    newest = sort_order != "oldest"
    has_date = bool(event.event_date)
    if not has_date:
        # Unknown dates always follow dated events and fall back to saved timestamp for tie-break
        return (1, 0, 0, 0, memory_created if not newest else "", event.id)

    parts = event.event_date.split("-")
    year = int(parts[0])
    if len(parts) == 3:
        month, day = int(parts[1]), int(parts[2])
    elif len(parts) == 2:
        month, day = int(parts[1]), (32 if newest else 0)
    else:
        month, day = (13 if newest else 0), (32 if newest else 0)

    if newest:
        return (0, -year, -month, -day, -event.id)
    return (0, year, month, day, event.id)


def _hydrate_memories_for_events(
    memory_ids: list[int],
    db_path: Path | None = None,
) -> dict[int, Memory]:
    """Fetch Memory objects cleanly without circular import."""
    from services.memory_service import get_memories_by_ids

    return get_memories_by_ids(memory_ids, db_path=db_path)


def _memory_entity_values(memory: Memory | None, entity_type: str) -> list[str]:
    """Extract normalized lowercase entity values from a Memory for filtering."""
    if memory is None:
        return []
    vals = [v.lower() for v in (memory.entities or {}).get(entity_type, [])]
    if entity_type == "people" and memory.person:
        vals.extend(p.strip().lower() for p in memory.person.split(",") if p.strip())
    return vals


def list_timeline_events(
    *,
    year: str | int | None = None,
    month: str | int | None = None,
    category: str | None = None,
    person: str | None = None,
    technology: str | None = None,
    project: str | None = None,
    entity: str | None = None,
    memory_id: int | None = None,
    sort_order: str = "newest",
    include_unknown_dates: bool = True,
    limit: int | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query timeline events with filters, memory linkage, and chronological sorting."""
    conditions: list[str] = []
    params: list[Any] = []

    if memory_id is not None:
        conditions.append("memory_id = ?")
        params.append(int(memory_id))
    if category and category != "All":
        conditions.append("lower(event_category) = lower(?)")
        params.append(category.strip())
    if not include_unknown_dates:
        conditions.append("event_date != ''")

    year_str = str(year).strip() if year not in (None, "", "All") else ""
    month_str = str(month).strip() if month not in (None, "", "All") else ""
    if year_str:
        conditions.append("substr(event_date, 1, 4) = ?")
        params.append(year_str[:4])
    if month_str:
        if len(month_str) >= 7 and "-" in month_str:
            conditions.append("substr(event_date, 1, 7) = ?")
            params.append(month_str[:7])
        else:
            try:
                m_int = int(month_str)
                conditions.append("length(event_date) >= 7 AND substr(event_date, 6, 2) = ?")
                params.append(f"{m_int:02d}")
            except ValueError:
                pass

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM timeline_events {where_sql}",
            params,
        ).fetchall()

    events = [_row_to_timeline_event(r) for r in rows]
    mem_map = _hydrate_memories_for_events([e.memory_id for e in events], db_path=db_path)

    person_q = person.strip().lower() if person and person != "All" else ""
    tech_q = technology.strip().lower() if technology and technology != "All" else ""
    proj_q = project.strip().lower() if project and project != "All" else ""
    entity_q = entity.strip().lower() if entity and entity != "All" else ""

    enriched_rows: list[dict[str, Any]] = []
    for ev in events:
        mem = mem_map.get(ev.memory_id)
        if mem is None:
            continue
        ev_entities_lower = [x.lower() for x in ev.entities]
        mem_flat_lower = [x.lower() for x in flatten_entities(mem.entities)]

        if person_q:
            people_pool = ev_entities_lower + _memory_entity_values(mem, "people")
            if not any(person_q in val for val in people_pool):
                continue
        if tech_q:
            tech_pool = (
                ev_entities_lower
                + _memory_entity_values(mem, "technologies")
                + [t.lower() for t in mem.tags]
            )
            if not any(tech_q in val for val in tech_pool):
                continue
        if proj_q:
            proj_pool = ev_entities_lower + _memory_entity_values(mem, "projects")
            if not any(proj_q in val for val in proj_pool):
                continue
        if entity_q:
            all_pool = ev_entities_lower + mem_flat_lower + [t.lower() for t in mem.tags]
            if mem.person:
                all_pool.append(mem.person.lower())
            if not any(entity_q in val for val in all_pool):
                continue

        enriched_rows.append(
            {
                "event": ev,
                "memory": mem,
                "event_date_display": format_event_date_label(ev.event_date, ev.date_precision),
                "saved_date_display": format_timestamp(mem.created_at),
            }
        )

    enriched_rows.sort(
        key=lambda item: _event_sort_key(
            item["event"],
            memory_created=item["memory"].created_at,
            sort_order=sort_order,
        )
    )
    if limit is not None and limit > 0:
        return enriched_rows[: int(limit)]
    return enriched_rows


def get_timeline_filter_options(db_path: Path | None = None) -> dict[str, list[str]]:
    """Return available years, months, categories, people, technologies, and projects."""
    items = list_timeline_events(sort_order="newest", db_path=db_path)
    years: set[str] = set()
    months: set[str] = set()
    categories: set[str] = set()
    people: set[str] = set()
    technologies: set[str] = set()
    projects: set[str] = set()

    for row in items:
        ev: TimelineEvent = row["event"]
        mem: Memory = row["memory"]
        categories.add(ev.event_category)
        if len(ev.event_date) >= 4:
            years.add(ev.event_date[:4])
        if len(ev.event_date) >= 7:
            months.add(ev.event_date[5:7])
        for p in (mem.entities or {}).get("people", []):
            people.add(p)
        if mem.person:
            for p in mem.person.split(","):
                if p.strip():
                    people.add(p.strip())
        for t in (mem.entities or {}).get("technologies", []):
            technologies.add(t)
        for pr in (mem.entities or {}).get("projects", []):
            projects.add(pr)
        # Also collect event-level entities that do not already duplicate typed lists
        known_typed = {x.lower() for x in people | technologies | projects}
        for ent in ev.entities:
            if ent.lower() not in known_typed and ev.event_category == "Project":
                projects.add(ent)

    return {
        "years": sorted(years, reverse=True),
        "months": sorted(months),
        "categories": sorted(categories),
        "people": sorted(people, key=str.lower),
        "technologies": sorted(technologies, key=str.lower),
        "projects": sorted(projects, key=str.lower),
    }


def get_timeline_stats(db_path: Path | None = None) -> dict[str, Any]:
    """Compute concise timeline KPIs and recent/learning history summaries for the dashboard."""
    all_items = list_timeline_events(sort_order="newest", db_path=db_path)
    by_category: dict[str, int] = {}
    dated_count = 0
    unknown_count = 0
    learning_buckets: dict[str, int] = {}

    for row in all_items:
        ev: TimelineEvent = row["event"]
        by_category[ev.event_category] = by_category.get(ev.event_category, 0) + 1
        if ev.event_date:
            dated_count += 1
        else:
            unknown_count += 1

        if ev.event_category in {"Learning", "Course", "Project"}:
            if len(ev.event_date) >= 7:
                period = ev.event_date[:7]
            elif len(ev.event_date) == 4:
                period = ev.event_date
            else:
                period = "Date Unknown"
            learning_buckets[period] = learning_buckets.get(period, 0) + 1

    sorted_categories = dict(
        sorted(by_category.items(), key=lambda pair: (-pair[1], pair[0]))
    )
    learning_activity = [
        {"period": period, "events": count}
        for period, count in sorted(
            learning_buckets.items(),
            key=lambda pair: ("~" if pair[0] == "Date Unknown" else pair[0]),
        )
    ]

    return {
        "total_events": len(all_items),
        "dated_events": dated_count,
        "unknown_date_events": unknown_count,
        "events_by_category": sorted_categories,
        "recent_events": all_items[:5],
        "learning_activity": learning_activity,
    }


def needs_gemini_timeline_extraction(memory: Memory) -> bool:
    """Return True only when memory content warrants Gemini historical event extraction."""
    body = clean_whitespace(memory.extracted_text or memory.original_content)
    summary = clean_whitespace(memory.summary)
    combined = f"{memory.title} {summary} {body}".strip()
    if len(combined) < 12:
        return False

    lowered = combined.lower()
    if memory.category in {"Education", "Career", "Travel", "Health and Fitness"}:
        return True
    if any((memory.entities or {}).get(k) for k in ("people", "courses", "projects", "dates", "technologies")):
        return True
    if re.search(r"\b(19\d{2}|20\d{2})\b", lowered):
        return True
    for m_name in _MONTH_LOOKUP:
        if len(m_name) >= 3 and re.search(rf"\b{re.escape(m_name)}\b", lowered):
            return True

    signal_words = (
        "learn", "learned", "study", "studied", "course", "project", "built",
        "completed", "started", "finished", "recommend", "suggested", "joined",
        "visited", "met", "discussed", "certified", "launched", "milestone",
    )
    return any(re.search(rf"\b{word}\w*\b", lowered) for word in signal_words)


def _build_timeline_prompt(memory: Memory) -> str:
    """Build a single-memory prompt excluding saved created_at so saved dates are never copied."""
    body = clean_whitespace(memory.extracted_text or memory.original_content)
    lines = [
        f"Title: {memory.title}",
        f"Memory Category: {memory.category}",
    ]
    if memory.person:
        lines.append(f"Associated People: {memory.person}")
    if memory.tags:
        lines.append(f"Tags: {', '.join(memory.tags)}")
    flat_ent = flatten_entities(memory.entities)
    if flat_ent:
        lines.append(f"Known Entities: {', '.join(flat_ent)}")
    if memory.summary:
        lines.append(f"Summary: {memory.summary}")
    lines.append(f"Memory Content:\n{body}")
    return "\n".join(lines)


def parse_and_validate_timeline_json(
    raw_text: str,
    *,
    source_text: str = "",
    max_events: int | None = None,
) -> dict[str, Any]:
    """Parse and strictly validate Gemini timeline JSON output without raising on malformed text."""
    cap = max(1, int(max_events if max_events is not None else config.TIMELINE_MAX_EVENTS_PER_MEMORY))
    parsed_list: list[Any] | None = None

    obj = _extract_json_object(raw_text)
    if obj is not None:
        raw_events = obj.get("events")
        if isinstance(raw_events, list):
            parsed_list = raw_events
        elif "event_title" in obj:
            parsed_list = [obj]
    else:
        text = (raw_text or "").strip()
        if text.startswith("["):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    parsed_list = loaded
            except json.JSONDecodeError:
                parsed_list = None

    if parsed_list is None:
        return {"valid": False, "events": []}

    validated: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for item in parsed_list:
        if not isinstance(item, dict):
            continue
        raw_title = item.get("event_title") or item.get("title")
        if not isinstance(raw_title, str):
            continue
        clean_title = truncate_text(" ".join(clean_whitespace(raw_title).split()), max_chars=120)
        if not clean_title:
            continue

        raw_desc = item.get("event_description") or item.get("description") or ""
        clean_desc = (
            truncate_text(" ".join(clean_whitespace(raw_desc).split()), max_chars=360)
            if isinstance(raw_desc, str)
            else ""
        )
        norm_date, norm_prec = normalize_event_date(
            item.get("event_date"),
            item.get("date_precision"),
            strict=False,
            source_text=source_text,
        )
        norm_cat = normalize_event_category(item.get("event_category") or item.get("category"))
        norm_entities = _normalize_entities_list(item.get("entities"))

        dedup_key = (clean_title.lower(), norm_date, norm_prec)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        validated.append(
            {
                "event_title": clean_title,
                "event_description": clean_desc,
                "event_date": norm_date,
                "date_precision": norm_prec,
                "event_category": norm_cat,
                "entities": norm_entities,
            }
        )
        if len(validated) >= cap:
            break

    return {"valid": True, "events": validated}


def extract_and_save_timeline_events(
    memory: Memory,
    *,
    db_path: Path | None = None,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
    replace_ai_events: bool = False,
) -> dict[str, Any]:
    """Analyze a single memory with Gemini (only when warranted) and persist valid events."""
    if not config.TIMELINE_ENABLED:
        return {"used_gemini": False, "extracted_count": 0, "events": [], "error": None}

    if not needs_gemini_timeline_extraction(memory):
        return {"used_gemini": False, "extracted_count": 0, "events": [], "error": None}

    source_text = "\n".join(
        part
        for part in (
            memory.title,
            memory.summary,
            memory.extracted_text or memory.original_content,
            memory.person,
            ", ".join(flatten_entities(memory.entities)),
        )
        if part
    )
    prompt = _build_timeline_prompt(memory)

    try:
        active_client, resolved_model = _create_client(
            api_key=api_key,
            model=model,
            client=llm_client,
            timeout_ms=30000,
        )
        response = active_client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=TIMELINE_SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )
    except Exception as exc:
        classified = _classify_gemini_error(exc, model_name=model or config.GEMINI_MODEL)
        logger.warning("Timeline extraction failed for memory #%s: %s", memory.id, classified)
        return {"used_gemini": True, "extracted_count": 0, "events": [], "error": str(classified)}

    parsed = parse_and_validate_timeline_json(
        getattr(response, "text", None) or "",
        source_text=source_text,
        max_events=config.TIMELINE_MAX_EVENTS_PER_MEMORY,
    )
    if not parsed["valid"]:
        logger.warning("Malformed timeline JSON returned for memory #%s.", memory.id)
        return {
            "used_gemini": True,
            "extracted_count": 0,
            "events": [],
            "error": "Malformed timeline JSON.",
        }

    if replace_ai_events:
        delete_timeline_events_for_memory(memory.id, preserve_manual=True, db_path=db_path)

    saved_events: list[TimelineEvent] = []
    for ev_data in parsed["events"]:
        created = create_timeline_event(
            memory_id=memory.id,
            event_title=ev_data["event_title"],
            event_description=ev_data["event_description"],
            event_date=ev_data["event_date"],
            date_precision=ev_data["date_precision"],
            event_category=ev_data["event_category"],
            entities=ev_data["entities"],
            is_manual=False,
            strict_date=False,
            db_path=db_path,
        )
        saved_events.append(created)

    return {
        "used_gemini": True,
        "extracted_count": len(saved_events),
        "events": saved_events,
        "error": None,
    }


def backfill_timeline_events(
    *,
    db_path: Path | None = None,
    api_key: str | None = None,
    model: str | None = None,
    llm_client: Any | None = None,
) -> dict[str, int]:
    """Scan memories that currently lack timeline events and extract missing ones."""
    from services.memory_service import list_memories

    memories = list_memories(db_path=db_path)
    memories_scanned = 0
    events_created = 0
    errors = 0

    for mem in memories:
        existing = get_timeline_events_for_memory(mem.id, db_path=db_path)
        if existing:
            continue
        memories_scanned += 1
        res = extract_and_save_timeline_events(
            mem,
            db_path=db_path,
            api_key=api_key,
            model=model,
            llm_client=llm_client,
        )
        events_created += int(res["extracted_count"])
        if res.get("error"):
            errors += 1

    return {
        "memories_scanned": memories_scanned,
        "events_created": events_created,
        "errors": errors,
    }


_HISTORY_SCAFFOLD_WORDS: frozenset[str] = frozenset(
    {
        "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
        "did", "do", "does", "done", "had", "have", "has", "was", "were", "is", "are",
        "i", "me", "my", "mine", "you", "your", "the", "a", "an", "and", "or", "in",
        "on", "at", "to", "from", "of", "for", "with", "about", "into", "over",
        "show", "list", "tell", "give", "find", "recall", "remember",
        "learn", "learned", "learning", "study", "studied", "studying",
        "mention", "mentioned", "mentioning",
        "work", "worked", "working", "start", "started", "starting",
        "finish", "finished", "complete", "completed",
        "recommend", "recommended", "recommendation", "recommendations",
        "happen", "happened", "before", "after", "during", "ago",
        "history", "historical", "timeline", "chronology", "chronological", "chronologically", "order",
        "last", "this", "next", "previous", "past", "month", "year", "week", "day", "time", "date", "dates",
        "topic", "topics", "course", "courses", "project", "projects",
        "event", "events", "person", "people", "technology", "technologies", "note", "notes",
        "saved", "memories", "memory", "all", "any", "particular",
    }
)


def is_temporal_or_history_question(query: str) -> bool:
    """Return True if the question asks about personal history, chronology, dates, or timelines."""
    lowered = " ".join((query or "").lower().split())
    if not lowered:
        return False
    temporal_cues = (
        "chronolog",
        "timeline",
        "history",
        "last month",
        "this month",
        "last year",
        "this year",
        "before i ",
        "after i ",
        "when did",
        "what did i learn",
        "what did i study",
        "which projects",
        "what projects",
        "which courses",
        "what courses",
        "over time",
        "happened",
    )
    if any(cue in lowered for cue in temporal_cues):
        return True
    if re.search(r"\b(19\d{2}|20\d{2})\b", lowered):
        return True
    for m_name in _MONTH_LOOKUP:
        if len(m_name) >= 3 and re.search(rf"\b{re.escape(m_name)}\b", lowered):
            return True
    return False


def _parse_query_period_prefixes(query: str, today: date | None = None) -> list[str]:
    """Extract explicit YYYY / YYYY-MM / YYYY-MM-DD prefixes mentioned or implied by a query."""
    ref = today or date.today()
    lowered = " ".join((query or "").lower().split())
    prefixes: list[str] = []

    if "last month" in lowered:
        y = ref.year if ref.month > 1 else ref.year - 1
        m = ref.month - 1 if ref.month > 1 else 12
        prefixes.append(f"{y:04d}-{m:02d}")
    elif "this month" in lowered:
        prefixes.append(f"{ref.year:04d}-{ref.month:02d}")
    elif "last year" in lowered:
        prefixes.append(f"{ref.year - 1:04d}")
    elif "this year" in lowered:
        prefixes.append(f"{ref.year:04d}")

    for m_full in re.finditer(r"\b([A-Za-z]+)\s+(\d{4})\b", query):
        mo = _MONTH_LOOKUP.get(m_full.group(1).lower())
        if mo:
            prefixes.append(f"{int(m_full.group(2)):04d}-{mo:02d}")

    for m_iso in re.finditer(r"\b(19\d{2}|20\d{2})(?:-(\d{2})(?:-(\d{2}))?)?\b", query):
        if m_iso.group(3):
            prefixes.append(f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}")
        elif m_iso.group(2):
            prefixes.append(f"{m_iso.group(1)}-{m_iso.group(2)}")
        else:
            prefixes.append(m_iso.group(1))

    return list(dict.fromkeys(prefixes))


def search_timeline_events(
    query: str,
    *,
    db_path: Path | None = None,
    limit: int = 8,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """Retrieve relevant chronological timeline events and linked memories for personal history RAG."""
    cleaned_q = clean_whitespace(query)
    if not cleaned_q:
        return []

    all_items = list_timeline_events(sort_order="oldest", db_path=db_path)
    if not all_items:
        return []

    lowered = cleaned_q.lower()
    period_prefixes = _parse_query_period_prefixes(cleaned_q, today=today)

    # Identify inferred target event categories only when broad intent is clear
    target_categories: set[str] = set()
    if any(w in lowered for w in ("learn", "learned", "study", "studied")):
        target_categories.update({"Learning", "Course", "Project"})
    if any(w in lowered for w in ("course", "courses")):
        target_categories.add("Course")
    if any(w in lowered for w in ("project", "projects")):
        target_categories.add("Project")
    if any(w in lowered for w in ("recommend", "recommended", "recommendation")):
        target_categories.add("Recommendation")

    raw_tokens = [t.strip(".-") for t in re.findall(r"[a-z0-9_+#.-]+", lowered)]
    topic_tokens = [
        tok for tok in raw_tokens
        if tok
        and tok not in _HISTORY_SCAFFOLD_WORDS
        and not re.fullmatch(r"(19\d{2}|20\d{2})(-\d{2}){0,2}", tok)
        and tok not in _MONTH_LOOKUP
        and len(tok) >= 2
    ]

    is_history_ask = is_temporal_or_history_question(cleaned_q)
    if not is_history_ask and not topic_tokens and not target_categories:
        return []

    scored_matches: list[tuple[int, dict[str, Any]]] = []
    for item in all_items:
        ev: TimelineEvent = item["event"]
        mem: Memory = item["memory"]
        haystack = " ".join(
            [
                ev.event_title,
                ev.event_description,
                ev.event_category,
                " ".join(ev.entities),
                mem.title,
                mem.summary,
                mem.extracted_text or mem.original_content,
                mem.person,
                " ".join(mem.tags),
                " ".join(flatten_entities(mem.entities)),
            ]
        ).lower()

        if period_prefixes:
            date_hit = any(ev.event_date.startswith(pref) for pref in period_prefixes) if ev.event_date else False
            saved_hit = any(mem.created_at.startswith(pref) for pref in period_prefixes)
            if not (date_hit or (not ev.event_date and saved_hit)):
                continue

        if topic_tokens:
            token_hits = sum(1 for tok in topic_tokens if tok in haystack)
            if token_hits == 0:
                continue
        else:
            token_hits = 0

        cat_hit = (
            1 if (not target_categories or ev.event_category in target_categories) else 0
        )
        if not topic_tokens and target_categories and not cat_hit:
            continue

        score = token_hits * 3 + cat_hit + (1 if ev.event_date else 0)
        scored_matches.append((score, item))

    # Return chronologically ordered unique events (oldest -> newest helps narrative answers)
    if not scored_matches:
        return []

    # Prioritize highest relevance when topic-focused, preserving chronological order among results
    scored_matches.sort(key=lambda pair: -pair[0])
    top_items = [pair[1] for pair in scored_matches[: max(1, int(limit))]]
    top_items.sort(
        key=lambda item: _event_sort_key(
            item["event"],
            memory_created=item["memory"].created_at,
            sort_order="oldest",
        )
    )
    return top_items
