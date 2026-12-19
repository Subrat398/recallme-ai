"""Helper functions for text cleaning, tag parsing, summarization, and formatting."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from uuid import uuid4

from utils import config
from utils.config import DEFAULT_CATEGORIES

# Simple keyword map for Phase 1 local category suggestions (no external API needed)
_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Education": (
        "course", "class", "study", "lecture", "teacher", "professor", "book",
        "tutorial", "python", "sql", "exam", "homework", "assignment", "learn",
    ),
    "Career": (
        "job", "interview", "resume", "colleague", "manager", "office", "meeting",
        "promotion", "salary", "project", "client", "career", "work",
    ),
    "Friends": (
        "friend", "buddy", "hangout", "party", "dinner", "coffee", "recommended",
    ),
    "Family": (
        "mom", "dad", "mother", "father", "sister", "brother", "family",
        "birthday", "anniversary", "parents", "home",
    ),
    "Shopping": (
        "buy", "purchase", "order", "shop", "store", "amazon", "price", "cart",
        "wishlist", "groceries", "gift",
    ),
    "Health and Fitness": (
        "doctor", "gym", "workout", "run", "diet", "medicine", "health",
        "sleep", "calories", "appointment", "vitamin",
    ),
    "Finance": (
        "bank", "tax", "budget", "invoice", "receipt", "expense", "invest",
        "loan", "rent", "bill", "payment", "money",
    ),
    "Travel": (
        "flight", "hotel", "trip", "travel", "vacation", "ticket", "train",
        "passport", "itinerary", "airport",
    ),
    "Ideas": (
        "idea", "brainstorm", "startup", "concept", "app", "prototype", "feature",
        "design", "invention",
    ),
    "Daily Tasks": (
        "todo", "to-do", "task", "remind", "reminder", "deadline", "finish",
        "schedule", "today", "tomorrow", "checklist",
    ),
}


def clean_whitespace(text: str) -> str:
    """Normalize excessive spaces and blank lines while keeping paragraph structure."""
    if not text:
        return ""
    lines = [line.strip() for line in text.strip().splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return re.sub(r"[ \t]+", " ", cleaned)


def parse_tags(raw_tags: str | list[str] | None) -> list[str]:
    """Parse comma-separated tags into a deduplicated list of clean lowercase tags."""
    if not raw_tags:
        return []

    if isinstance(raw_tags, str):
        parts = raw_tags.split(",")
    else:
        parts = list(raw_tags)

    seen: set[str] = set()
    cleaned_tags: list[str] = []
    for part in parts:
        tag = part.strip().lower()
        # Collapse multiple internal spaces to a single space
        tag = re.sub(r"\s+", " ", tag)
        if tag and tag not in seen:
            seen.add(tag)
            cleaned_tags.append(tag)
    return cleaned_tags


def generate_fallback_summary(text: str, max_length: int = 180) -> str:
    """Create a concise extractive summary from the user's own text without inventing details."""
    normalized = " ".join(clean_whitespace(text).split())
    if not normalized:
        return ""

    if len(normalized) <= max_length:
        return normalized

    # Prefer stopping cleanly at a sentence boundary if one fits reasonably well
    sentence_match = re.match(r"^(.{40,}?[.!?])(?:\s|$)", normalized)
    if sentence_match and len(sentence_match.group(1)) <= max_length:
        return sentence_match.group(1)

    truncated = normalized[: max_length - 3].rsplit(" ", 1)[0].strip()
    if not truncated:
        truncated = normalized[: max_length - 3].strip()
    return f"{truncated}..."


def suggest_category(text: str, title: str = "") -> str:
    """Suggest a sensible category using simple keyword matching."""
    combined = f"{title} {text}".lower()
    if not combined.strip():
        return "Important Information"

    best_category = "Important Information"
    best_score = 0

    for category, keywords in _CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", combined))
        if score > best_score:
            best_score = score
            best_category = category

    if best_category in DEFAULT_CATEGORIES:
        return best_category
    return "Important Information"


def format_timestamp(iso_timestamp: str | None) -> str:
    """Format an ISO-8601 timestamp string into a readable local display string."""
    if not iso_timestamp:
        return "N/A"
    try:
        dt = datetime.fromisoformat(iso_timestamp)
        return dt.strftime("%b %d, %Y at %I:%M %p")
    except ValueError:
        return iso_timestamp


def truncate_text(text: str, max_chars: int = 220) -> str:
    """Shorten long text for card previews without breaking words."""
    if not text or len(text) <= max_chars:
        return text
    shortened = text[: max_chars - 3].rsplit(" ", 1)[0].strip()
    if not shortened:
        shortened = text[: max_chars - 3].strip()
    return f"{shortened}..."


def validate_upload(
    filename: str,
    file_bytes: bytes,
    allowed_extensions: tuple[str, ...],
    max_size_mb: int | None = None,
) -> str:
    """Validate upload filename, extension, non-empty content, and max file size."""
    if not filename or not filename.strip():
        raise ValueError("Uploaded file must have a valid filename.")

    ext = Path(filename.strip()).suffix.lower()
    if ext not in allowed_extensions:
        allowed_str = ", ".join(allowed_extensions)
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Allowed types: {allowed_str}."
        )

    if not file_bytes:
        raise ValueError("Uploaded file is empty (0 bytes).")

    limit_mb = max_size_mb if max_size_mb is not None else config.MAX_UPLOAD_SIZE_MB
    max_bytes = max(1, int(limit_mb)) * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise ValueError(
            f"File size ({size_mb:.2f} MB) exceeds the {limit_mb} MB limit."
        )

    return ext


def save_upload_bytes(
    filename: str,
    file_bytes: bytes,
    subdir: str,
    uploads_dir: Path | None = None,
) -> Path:
    """Save validated upload bytes with a safe unique filename inside UPLOADS_DIR."""
    base_uploads = (Path(uploads_dir) if uploads_dir is not None else config.UPLOADS_DIR).resolve()
    safe_subdir = re.sub(r"[^A-Za-z0-9_-]+", "", subdir) or "files"
    target_dir = (base_uploads / safe_subdir).resolve()
    if not target_dir.is_relative_to(base_uploads):
        raise ValueError("Invalid upload destination directory.")
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_path = Path(filename.strip())
    ext = raw_path.suffix.lower()
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_path.stem).strip("_")[:50] or "upload"
    unique_suffix = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
    target_path = (target_dir / f"{safe_stem}_{unique_suffix}{ext}").resolve()

    if not target_path.is_relative_to(target_dir):
        raise ValueError("Unsafe upload file path detected.")

    target_path.write_bytes(file_bytes)
    return target_path


def format_relative_storage_path(file_path: Path) -> str:
    """Return a clean project-relative path string when inside BASE_DIR."""
    resolved = file_path.resolve()
    try:
        return str(resolved.relative_to(config.BASE_DIR.resolve()))
    except ValueError:
        return str(resolved)


def suggest_title_from_text(
    text: str, fallback_filename: str = "", max_length: int = 80
) -> str:
    """Suggest a concise memory title from extracted text or the uploaded filename."""
    normalized = " ".join(clean_whitespace(text).split())
    if normalized:
        first_sentence = re.split(r"(?<=[.!?])\s+", normalized, maxsplit=1)[0].strip()
        candidate = first_sentence if len(first_sentence) >= 8 else normalized
        if len(candidate) <= max_length:
            return candidate
        shortened = candidate[: max_length - 3].rsplit(" ", 1)[0].strip()
        return f"{shortened or candidate[: max_length - 3].strip()}..."

    if fallback_filename:
        stem = Path(fallback_filename).stem.replace("_", " ").replace("-", " ").strip()
        if stem:
            return stem[:max_length]
    return "Untitled Memory"
