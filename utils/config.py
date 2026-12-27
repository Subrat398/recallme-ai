"""Application configuration loaded safely from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the RecallMe AI project
BASE_DIR = Path(__file__).resolve().parent.parent

# Load variables from .env if present (does not fail if .env is missing)
ENV_FILE_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE_PATH)


def _resolve_path(raw_path: str, default_relative: str) -> Path:
    """Resolve a relative or absolute path anchored at BASE_DIR."""
    candidate = Path(raw_path) if raw_path else Path(default_relative)
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    return candidate


APP_NAME: str = os.getenv("APP_NAME", "RecallMe AI – Your Second Brain")
DATABASE_PATH: Path = _resolve_path(os.getenv("DATABASE_PATH", ""), "data/recallme.db")
CHROMA_DB_PATH: Path = _resolve_path(os.getenv("CHROMA_DB_PATH", ""), "chroma_db")
UPLOADS_DIR: Path = _resolve_path(os.getenv("UPLOADS_DIR", ""), "uploads")

try:
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
except ValueError:
    MAX_UPLOAD_SIZE_MB = 25

# LLM / AI settings (configured in .env, activated in later phases)
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "base").strip()
TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "").strip()


def _safe_int_env(name: str, default: int, min_value: int = 1) -> int:
    """Parse an integer environment variable safely with a lower bound."""
    try:
        return max(min_value, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _safe_float_env(
    name: str,
    default: float,
    min_value: float | None = 0.0,
    max_value: float | None = None,
) -> float:
    """Parse a float environment variable safely with optional bounds."""
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    return value


def _safe_bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable safely."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    return default


# Hybrid search & Reciprocal Rank Fusion (RRF) configuration
SEMANTIC_TOP_K: int = _safe_int_env("SEMANTIC_TOP_K", 10, min_value=1)
KEYWORD_TOP_K: int = _safe_int_env("KEYWORD_TOP_K", 10, min_value=1)
RRF_K: int = _safe_int_env("RRF_K", 60, min_value=1)
HYBRID_SEMANTIC_WEIGHT: float = _safe_float_env("HYBRID_SEMANTIC_WEIGHT", 1.0, min_value=0.0)
HYBRID_KEYWORD_WEIGHT: float = _safe_float_env("HYBRID_KEYWORD_WEIGHT", 1.0, min_value=0.0)

# Cross-Encoder Reranking configuration (logits calibrated on MS MARCO MiniLM)
RERANKER_ENABLED: bool = _safe_bool_env("RERANKER_ENABLED", True)
RERANKER_MODEL: str = (
    os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
    or "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
RERANKER_CANDIDATE_TOP_K: int = _safe_int_env("RERANKER_CANDIDATE_TOP_K", 12, min_value=1)
RERANKER_FINAL_TOP_K: int = _safe_int_env("RERANKER_FINAL_TOP_K", 5, min_value=1)
RERANKER_BATCH_SIZE: int = _safe_int_env("RERANKER_BATCH_SIZE", 16, min_value=1)
RERANKER_THRESHOLD: float = _safe_float_env(
    "RERANKER_THRESHOLD", -6.0, min_value=-20.0, max_value=20.0
)

# Contextual conversation & question-rewriting configuration
CONVERSATION_CONTEXT_ENABLED: bool = _safe_bool_env("CONVERSATION_CONTEXT_ENABLED", True)
CONVERSATION_CONTEXT_TURNS: int = _safe_int_env("CONVERSATION_CONTEXT_TURNS", 4, min_value=1)
CONVERSATION_REWRITE_ENABLED: bool = _safe_bool_env("CONVERSATION_REWRITE_ENABLED", True)
CONVERSATION_MAX_CONTEXT_LENGTH: int = _safe_int_env(
    "CONVERSATION_MAX_CONTEXT_LENGTH", 1500, min_value=200
)

# Voice conversation (local Whisper STT + local offline TTS) configuration
VOICE_ENABLED: bool = _safe_bool_env("VOICE_ENABLED", True)
VOICE_TTS_ENABLED: bool = _safe_bool_env("VOICE_TTS_ENABLED", True)
VOICE_TTS_ENGINE: str = (
    os.getenv("VOICE_TTS_ENGINE", "auto").strip().lower() or "auto"
)
VOICE_TTS_VOICE: str = os.getenv("VOICE_TTS_VOICE", "").strip()
VOICE_TTS_RATE: int = _safe_int_env("VOICE_TTS_RATE", 185, min_value=90)
VOICE_MIN_DURATION_SECONDS: float = _safe_float_env(
    "VOICE_MIN_DURATION_SECONDS", 0.3, min_value=0.05
)
VOICE_MAX_DURATION_SECONDS: float = _safe_float_env(
    "VOICE_MAX_DURATION_SECONDS", 120.0, min_value=5.0
)
VOICE_MAX_UPLOAD_SIZE_MB: int = _safe_int_env("VOICE_MAX_UPLOAD_SIZE_MB", 15, min_value=1)

# Phase 7 Update 1: Smart Memory Understanding (auto summary, tags, entities)
SMART_MEMORY_ENABLED: bool = _safe_bool_env("SMART_MEMORY_ENABLED", True)
SMART_SUMMARY_ENABLED: bool = _safe_bool_env("SMART_SUMMARY_ENABLED", True)
SMART_AUTO_TAGS_ENABLED: bool = _safe_bool_env("SMART_AUTO_TAGS_ENABLED", True)
SMART_ENTITY_EXTRACTION_ENABLED: bool = _safe_bool_env(
    "SMART_ENTITY_EXTRACTION_ENABLED", True
)
SMART_AUTO_TAG_MIN: int = _safe_int_env("SMART_AUTO_TAG_MIN", 3, min_value=1)
SMART_AUTO_TAG_MAX: int = _safe_int_env("SMART_AUTO_TAG_MAX", 5, min_value=1)
SMART_SUMMARY_MAX_CHARS: int = _safe_int_env("SMART_SUMMARY_MAX_CHARS", 240, min_value=60)

# Phase 7 Update 2: Intelligent Duplicate Detection & Safe Merging
# Initial configurable heuristic thresholds (tune once a larger personal memory evaluation set is available).
# Semantic thresholds are cosine similarities [0.1..1.0]; rerank thresholds stay separate as MS MARCO logits.
DUPLICATE_DETECTION_ENABLED: bool = _safe_bool_env("DUPLICATE_DETECTION_ENABLED", True)
DUPLICATE_CANDIDATE_TOP_K: int = _safe_int_env("DUPLICATE_CANDIDATE_TOP_K", 5, min_value=1)
DUPLICATE_HIGH_SEMANTIC_THRESHOLD: float = _safe_float_env(
    "DUPLICATE_HIGH_SEMANTIC_THRESHOLD", 0.75, min_value=0.1, max_value=1.0
)
DUPLICATE_HIGH_COMBO_SEMANTIC: float = _safe_float_env(
    "DUPLICATE_HIGH_COMBO_SEMANTIC", 0.60, min_value=0.1, max_value=1.0
)
DUPLICATE_HIGH_RERANK_THRESHOLD: float = _safe_float_env(
    "DUPLICATE_HIGH_RERANK_THRESHOLD", 5.5, min_value=-20.0, max_value=20.0
)
DUPLICATE_MEDIUM_SEMANTIC_THRESHOLD: float = _safe_float_env(
    "DUPLICATE_MEDIUM_SEMANTIC_THRESHOLD", 0.48, min_value=0.1, max_value=1.0
)
DUPLICATE_MEDIUM_COMBO_SEMANTIC: float = _safe_float_env(
    "DUPLICATE_MEDIUM_COMBO_SEMANTIC", 0.35, min_value=0.1, max_value=1.0
)
DUPLICATE_MEDIUM_RERANK_THRESHOLD: float = _safe_float_env(
    "DUPLICATE_MEDIUM_RERANK_THRESHOLD", 0.0, min_value=-20.0, max_value=20.0
)

# Phase 7 Update 3: Intelligent Memory Connections
CONNECTIONS_ENABLED: bool = _safe_bool_env("CONNECTIONS_ENABLED", True)
CONNECTIONS_CANDIDATE_LIMIT: int = _safe_int_env("CONNECTIONS_CANDIDATE_LIMIT", 5, min_value=1)
CONNECTIONS_MIN_CONFIDENCE: float = _safe_float_env(
    "CONNECTIONS_MIN_CONFIDENCE", 0.55, min_value=0.1, max_value=1.0
)
CONNECTIONS_MAX_PER_MEMORY: int = _safe_int_env("CONNECTIONS_MAX_PER_MEMORY", 5, min_value=1)

RELATIONSHIP_TYPES: tuple[str, ...] = (
    "Related to",
    "Learned from",
    "Used in",
    "Recommended by",
    "Part of",
    "Associated with",
    "Follow-up to",
)

# Phase 7 Update 4: Memory Timeline & Personal History
TIMELINE_ENABLED: bool = _safe_bool_env("TIMELINE_ENABLED", True)
TIMELINE_MAX_EVENTS_PER_MEMORY: int = _safe_int_env(
    "TIMELINE_MAX_EVENTS_PER_MEMORY", 5, min_value=1
)

TIMELINE_DATE_PRECISIONS: tuple[str, ...] = (
    "exact",
    "month",
    "year",
    "unknown",
)

TIMELINE_CATEGORIES: tuple[str, ...] = (
    "Learning",
    "Project",
    "Course",
    "Career",
    "Recommendation",
    "Milestone",
    "Travel",
    "Health",
    "Personal",
    "Event",
)

# Phase 8: Advanced Intelligence (Multi-Hop, Knowledge Graph, Evidence, Smart Retrieval)
REASONING_ENABLED: bool = _safe_bool_env("REASONING_ENABLED", True)
REASONING_MAX_HOPS: int = min(5, _safe_int_env("REASONING_MAX_HOPS", 3, min_value=1))
REASONING_MAX_MEMORIES: int = min(20, _safe_int_env("REASONING_MAX_MEMORIES", 8, min_value=2))
MULTIHOP_MAX_SUBQUERIES: int = min(6, _safe_int_env("MULTIHOP_MAX_SUBQUERIES", 3, min_value=1))
EVIDENCE_LOW_CONFIDENCE_THRESHOLD: float = _safe_float_env(
    "EVIDENCE_LOW_CONFIDENCE_THRESHOLD", 0.65, min_value=0.1, max_value=1.0
)
KNOWLEDGE_GRAPH_ENABLED: bool = _safe_bool_env("KNOWLEDGE_GRAPH_ENABLED", True)

# Lightweight Cloud Deployment Mode (fits <= 512 MB RAM without local PyTorch/Chroma/Whisper)
RECALLME_LITE_MODE: bool = _safe_bool_env("RECALLME_LITE_MODE", False)
EMBEDDING_PROVIDER: str = (
    os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower() or "auto"
)
GEMINI_EMBEDDING_MODEL: str = (
    os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    or "gemini-embedding-001"
)
GEMINI_EMBEDDING_DIM: int = min(
    3072, _safe_int_env("GEMINI_EMBEDDING_DIM", 384, min_value=64)
)

GRAPH_NODE_TYPES: tuple[str, ...] = (
    "memory",
    "person",
    "organization",
    "technology",
    "course",
    "project",
    "place",
    "timeline_event",
)

# Allowed upload extensions by source type
ALLOWED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".m4a")
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg")
ALLOWED_PDF_EXTENSIONS: tuple[str, ...] = (".pdf",)

# Standard memory categories defined for RecallMe AI
DEFAULT_CATEGORIES: tuple[str, ...] = (
    "Education",
    "Career",
    "Friends",
    "Family",
    "Shopping",
    "Health and Fitness",
    "Finance",
    "Travel",
    "Ideas",
    "Daily Tasks",
    "Important Information",
)

# Supported memory source types
SOURCE_TYPES: tuple[str, ...] = ("text", "audio", "image", "pdf")


def is_gemini_configured() -> bool:
    """Return True if a non-placeholder Gemini API key is present."""
    return bool(GEMINI_API_KEY) and GEMINI_API_KEY != "your_gemini_api_key_here"
