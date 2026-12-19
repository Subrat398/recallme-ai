"""Smart Memory Understanding service: auto-summary, auto-tags, and entity extraction."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from google.genai import types

from services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
    _classify_gemini_error,
    _create_client,
)
from utils import config
from utils.helpers import clean_whitespace, parse_tags, truncate_text

logger = logging.getLogger(__name__)

ENTITY_TYPES: tuple[str, ...] = (
    "people",
    "organizations",
    "places",
    "technologies",
    "courses",
    "projects",
    "dates",
)

ENTITY_LABELS: dict[str, str] = {
    "people": "People",
    "organizations": "Organizations",
    "places": "Places",
    "technologies": "Technologies",
    "courses": "Courses",
    "projects": "Projects",
    "dates": "Important Dates",
}

_ENTITY_KEY_ALIASES: dict[str, str] = {
    "people": "people",
    "person": "people",
    "organizations": "organizations",
    "organization": "organizations",
    "org": "organizations",
    "orgs": "organizations",
    "companies": "organizations",
    "company": "organizations",
    "places": "places",
    "place": "places",
    "locations": "places",
    "location": "places",
    "technologies": "technologies",
    "technology": "technologies",
    "tech": "technologies",
    "tools": "technologies",
    "courses": "courses",
    "course": "courses",
    "projects": "projects",
    "project": "projects",
    "dates": "dates",
    "date": "dates",
    "important_dates": "dates",
}

SMART_MEMORY_SYSTEM_PROMPT = """You extract structured metadata for ONE personal memory note.

Rules you MUST follow:
1. Rely STRICTLY on the single memory text provided below. NEVER invent people, organizations, places, courses, projects, technologies, tags, or dates that are not explicitly supported by the text.
2. Output valid JSON matching this exact schema:
{
  "summary": "1-2 concise factual sentences summarizing only what is written in the memory.",
  "tags": ["tag1", "tag2", "tag3"],
  "entities": {
    "people": [],
    "organizations": [],
    "places": [],
    "technologies": [],
    "courses": [],
    "projects": [],
    "dates": []
  }
}
3. Provide 3 to 5 relevant, concise lowercase tags (reuse matching preferred existing tags when appropriate).
4. Leave any entity array empty [] if none are explicitly mentioned in the memory.
5. Output raw JSON only, with no extra commentary.
"""


def validate_entities_dict(raw_entities: Any) -> dict[str, list[str]]:
    """Validate and normalize a structured entities mapping safely."""
    if not isinstance(raw_entities, dict):
        return {}

    normalized: dict[str, list[str]] = {}
    seen_by_type: dict[str, set[str]] = {}

    for raw_key, raw_vals in raw_entities.items():
        if not isinstance(raw_key, str):
            continue
        canonical = _ENTITY_KEY_ALIASES.get(raw_key.strip().lower())
        if canonical is None:
            continue

        if isinstance(raw_vals, str):
            items: list[Any] = [v.strip() for v in raw_vals.split(",") if v.strip()]
        elif isinstance(raw_vals, (list, tuple)):
            items = list(raw_vals)
        else:
            continue

        bucket = normalized.setdefault(canonical, [])
        seen = seen_by_type.setdefault(canonical, set())
        for item in items:
            if not isinstance(item, str):
                continue
            cleaned = " ".join(clean_whitespace(item).split())
            if not cleaned or len(cleaned) > 80:
                continue
            key_lower = cleaned.lower()
            if key_lower not in seen:
                seen.add(key_lower)
                bucket.append(cleaned)
            if len(bucket) >= 12:
                break

    return {k: v for k, v in normalized.items() if v}


def flatten_entities(entities: dict[str, list[str]] | None) -> list[str]:
    """Return a deduplicated list of entity display strings across all entity types."""
    if not entities:
        return []
    seen: set[str] = set()
    flat: list[str] = []
    for entity_type in ENTITY_TYPES:
        for val in entities.get(entity_type, []):
            cleaned = " ".join(str(val).split())
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                flat.append(cleaned)
    return flat


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Safely parse a JSON object from raw LLM text, stripping optional markdown fences."""
    text = (raw_text or "").strip()
    if not text:
        return None

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def parse_and_validate_enrichment_json(
    raw_text: str,
    category: str = "",
    max_tags: int | None = None,
    max_summary_chars: int | None = None,
) -> dict[str, Any]:
    """Parse and validate Gemini smart-memory JSON output without raising on malformed text."""
    resolved_max_tags = max(1, int(max_tags if max_tags is not None else config.SMART_AUTO_TAG_MAX))
    resolved_max_summary = max(
        60,
        int(max_summary_chars if max_summary_chars is not None else config.SMART_SUMMARY_MAX_CHARS),
    )

    parsed = _extract_json_object(raw_text)
    if parsed is None:
        return {"summary": "", "tags": [], "entities": {}, "valid": False}

    raw_summary = parsed.get("summary")
    clean_summary = ""
    if isinstance(raw_summary, str):
        collapsed = " ".join(clean_whitespace(raw_summary).split())
        if collapsed:
            clean_summary = truncate_text(collapsed, max_chars=resolved_max_summary)

    raw_tags = parsed.get("tags")
    cleaned_tags: list[str] = []
    if isinstance(raw_tags, str):
        cleaned_tags = parse_tags(raw_tags)
    elif isinstance(raw_tags, list):
        str_items = [str(item) for item in raw_tags if isinstance(item, str)]
        cleaned_tags = parse_tags(str_items)

    # Filter out overly long phrases; keep normalized 1..SMART_AUTO_TAG_MAX tags
    valid_tags = [t for t in cleaned_tags if 1 <= len(t) <= 36][:resolved_max_tags]

    # Validate structured entities
    entities = validate_entities_dict(parsed.get("entities"))

    return {
        "summary": clean_summary,
        "tags": valid_tags,
        "entities": entities,
        "valid": True,
        "category_hint": category,
    }


def _build_enrichment_prompt(
    title: str,
    content: str,
    category: str = "",
    person: str = "",
    source_type: str = "text",
    existing_tags: list[str] | None = None,
) -> str:
    """Build a single-memory enrichment prompt (never sends any other memories)."""
    lines = [
        f"Title: {clean_whitespace(title)}",
        f"Category: {clean_whitespace(category) or 'Important Information'}",
        f"Source Type: {source_type}",
    ]
    if person and person.strip():
        lines.append(f"Manually Noted People: {clean_whitespace(person)}")
    if existing_tags:
        tag_vocab = ", ".join(parse_tags(existing_tags)[:25])
        if tag_vocab:
            lines.append(f"Preferred Existing Tag Vocabulary (reuse only if relevant): {tag_vocab}")
    lines.append(f"Memory Content:\n{clean_whitespace(content)}")
    return "\n".join(lines)


def enrich_memory_content(
    title: str,
    content: str,
    category: str = "Important Information",
    person: str = "",
    source_type: str = "text",
    existing_tags: list[str] | None = None,
    api_key: str | None = None,
    model: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Generate validated summary, 3-5 tags, and structured entities for a single memory."""
    cleaned_content = clean_whitespace(content)
    if not cleaned_content or not config.SMART_MEMORY_ENABLED:
        return {
            "summary": "",
            "tags": [],
            "entities": {},
            "enriched": False,
            "error": None,
        }

    if client is None and not (api_key or config.is_gemini_configured()):
        return {
            "summary": "",
            "tags": [],
            "entities": {},
            "enriched": False,
            "error": "Gemini API key not configured.",
        }

    prompt = _build_enrichment_prompt(
        title=title,
        content=cleaned_content,
        category=category,
        person=person,
        source_type=source_type,
        existing_tags=existing_tags,
    )

    try:
        active_client, resolved_model = _create_client(
            api_key=api_key,
            model=model,
            client=client,
            timeout_ms=15000,
        )
        try:
            response = active_client.models.generate_content(
                model=resolved_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SMART_MEMORY_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_output_tokens=400,
                    response_mime_type="application/json",
                ),
            )
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise _classify_gemini_error(exc, model_name=resolved_model) from exc
    except (LLMConfigurationError, LLMServiceError) as exc:
        logger.warning("Smart memory enrichment skipped due to LLM error: %s", exc)
        return {
            "summary": "",
            "tags": [],
            "entities": {},
            "enriched": False,
            "error": str(exc),
        }

    raw_text = (getattr(response, "text", None) or "").strip()
    validated = parse_and_validate_enrichment_json(raw_text, category=category)
    if not validated["valid"]:
        logger.warning("Smart memory enrichment received malformed JSON; using safe fallback.")
        return {
            "summary": "",
            "tags": [],
            "entities": {},
            "enriched": False,
            "error": "Malformed JSON from Gemini enrichment.",
        }

    return {
        "summary": validated["summary"] if config.SMART_SUMMARY_ENABLED else "",
        "tags": validated["tags"] if config.SMART_AUTO_TAGS_ENABLED else [],
        "entities": validated["entities"] if config.SMART_ENTITY_EXTRACTION_ENABLED else {},
        "enriched": True,
        "error": None,
    }
