"""Cross-Encoder reranking service for RecallMe AI (Phase 6, Update 2)."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import inspect
import logging
import math
import os
import time
from typing import Any

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from database.models import Memory
from utils import config
from utils.helpers import clean_whitespace, truncate_text

logger = logging.getLogger(__name__)


class RerankerError(RuntimeError):
    """Base error raised when Cross-Encoder loading or scoring fails."""


class RerankerLoadError(RerankerError):
    """Raised when the Cross-Encoder model cannot be loaded."""


class RerankerInferenceError(RerankerError):
    """Raised when Cross-Encoder inference fails or returns invalid scores."""


@lru_cache(maxsize=2)
def _load_cross_encoder_cached(model_name: str, device: str = "cpu") -> Any:
    """Load and cache a SentenceTransformer CrossEncoder instance cleanly once per process."""
    from sentence_transformers import CrossEncoder

    started = time.perf_counter()
    try:
        model = CrossEncoder(model_name, device=device, local_files_only=True)
    except Exception:
        try:
            model = CrossEncoder(model_name, device=device)
        except Exception as exc:
            raise RerankerLoadError(
                f"Failed to load Cross-Encoder model '{model_name}': {exc}"
            ) from exc

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "Loaded Cross-Encoder model '%s' on device '%s' in %.1f ms",
        model_name,
        device,
        elapsed_ms,
    )
    return model


def get_reranker_model(model_name: str | None = None, device: str = "cpu") -> Any:
    """Lazily load and reuse the cached Cross-Encoder model."""
    resolved_model = (model_name or config.RERANKER_MODEL).strip()
    if not resolved_model:
        raise RerankerLoadError("RERANKER_MODEL is empty or not configured.")
    return _load_cross_encoder_cached(resolved_model, device=device)


def clear_reranker_cache() -> None:
    """Clear the cached Cross-Encoder instance (useful for testing or model swaps)."""
    _load_cross_encoder_cached.cache_clear()


def get_reranker_cache_info() -> Any:
    """Expose lru_cache statistics for diagnostics and tests."""
    return _load_cross_encoder_cached.cache_info()


_SOURCE_LABELS: dict[str, str] = {
    "text": "Text note",
    "audio": "Audio note",
    "image": "Image note",
    "pdf": "PDF document",
}


def build_rerank_document(memory: Memory, max_chars: int = 1800) -> str:
    """Build a natural prose passage from a Memory for Cross-Encoder pair scoring."""
    body = clean_whitespace(memory.extracted_text or memory.original_content or memory.summary)
    parts: list[str] = []
    source_label = _SOURCE_LABELS.get(memory.source_type, f"{memory.source_type} note")
    title = clean_whitespace(memory.title)
    category = clean_whitespace(memory.category)
    header = f"{source_label} — {title}" if title else source_label
    if category:
        header = f"{header} ({category})"
    parts.append(f"{header}.")
    if body:
        parts.append(" ".join(body.split()))
    summary_text = clean_whitespace(memory.summary)
    if summary_text and summary_text not in body:
        parts.append(f"Summary: {' '.join(summary_text.split())}")
    if memory.person:
        parts.append(f"People: {clean_whitespace(memory.person)}.")
    if memory.entities:
        entity_vals: list[str] = []
        for vals in memory.entities.values():
            entity_vals.extend(vals)
        if entity_vals:
            parts.append(f"Entities: {', '.join(dict.fromkeys(entity_vals))}.")
    if memory.tags:
        parts.append(f"Tags: {', '.join(memory.tags)}.")
    combined = " ".join(parts)
    return truncate_text(combined, max_chars=max_chars)


def _predict_scores(model: Any, pairs: list[tuple[str, str]], batch_size: int) -> list[float]:
    """Run batched Cross-Encoder inference and normalize numeric outputs to float."""
    predict_fn = getattr(model, "predict", None)
    if not callable(predict_fn):
        raise RerankerInferenceError("Reranker object does not expose a callable predict() method.")

    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(predict_fn)
        params = sig.parameters
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if accepts_kwargs or "batch_size" in params:
            kwargs["batch_size"] = max(1, int(batch_size))
        if accepts_kwargs or "show_progress_bar" in params:
            kwargs["show_progress_bar"] = False
    except (TypeError, ValueError):
        pass

    try:
        raw_scores = predict_fn(pairs, **kwargs)
    except Exception as exc:
        raise RerankerInferenceError(f"Cross-Encoder prediction failed: {exc}") from exc

    # Convert numpy array / torch tensor / sequence into finite Python floats
    if hasattr(raw_scores, "tolist"):
        raw_list = raw_scores.tolist()
    else:
        raw_list = list(raw_scores)

    scores: list[float] = []
    for val in raw_list:
        if isinstance(val, (list, tuple)):
            if not val:
                raise RerankerInferenceError("Cross-Encoder returned an empty score vector.")
            num = float(val[0])
        else:
            num = float(val)
        if not math.isfinite(num):
            raise RerankerInferenceError("Cross-Encoder returned non-finite relevance score.")
        scores.append(num)

    if len(scores) != len(pairs):
        raise RerankerInferenceError(
            f"Cross-Encoder score count mismatch: expected {len(pairs)}, got {len(scores)}."
        )
    return scores


def rerank_candidates_with_meta(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int | None = None,
    threshold: float | None = None,
    apply_threshold: bool = False,
    model_name: str | None = None,
    batch_size: int | None = None,
    reranker_model: Any | None = None,
    fallback_on_error: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score, sort, and optionally threshold-filter retrieved memory candidates."""
    resolved_top_k = max(1, int(top_k if top_k is not None else config.RERANKER_FINAL_TOP_K))
    resolved_threshold = float(threshold if threshold is not None else config.RERANKER_THRESHOLD)
    resolved_batch_size = max(1, int(batch_size if batch_size is not None else config.RERANKER_BATCH_SIZE))
    cleaned_query = clean_whitespace(query)

    meta: dict[str, Any] = {
        "reranked": False,
        "fallback_used": False,
        "candidate_count": len(candidates),
        "kept_count": 0,
        "threshold_applied": apply_threshold,
        "threshold": resolved_threshold,
        "model_name": (model_name or config.RERANKER_MODEL).strip(),
        "latency_ms": 0.0,
        "error": None,
    }

    if not cleaned_query or not candidates:
        return [], meta

    pairs: list[tuple[str, str]] = []
    valid_candidates: list[dict[str, Any]] = []
    for item in candidates:
        memory = item.get("memory")
        if memory is None:
            continue
        doc_text = build_rerank_document(memory)
        if not doc_text:
            continue
        pairs.append((cleaned_query, doc_text))
        valid_candidates.append(item)

    if not valid_candidates:
        return [], meta

    started = time.perf_counter()
    if reranker_model is None and (
        config.RECALLME_LITE_MODE
        or importlib.util.find_spec("sentence_transformers") is None
    ):
        meta["fallback_used"] = True
        fallback_items: list[dict[str, Any]] = []
        for item in valid_candidates[:resolved_top_k]:
            cloned = dict(item)
            cloned["retrieval_sources"] = list(item.get("retrieval_sources") or [])
            cloned["rerank_score"] = None
            cloned["reranked"] = False
            fallback_items.append(cloned)
        meta["kept_count"] = len(fallback_items)
        return fallback_items, meta

    try:
        model = reranker_model if reranker_model is not None else get_reranker_model(model_name=model_name)
        scores = _predict_scores(model, pairs, batch_size=resolved_batch_size)
    except Exception as exc:
        meta["latency_ms"] = (time.perf_counter() - started) * 1000.0
        meta["error"] = str(exc)
        if not fallback_on_error:
            raise RerankerError(str(exc)) from exc

        logger.warning("Cross-Encoder reranking skipped (falling back to hybrid order): %s", exc)
        meta["fallback_used"] = True
        fallback_items: list[dict[str, Any]] = []
        for item in valid_candidates[:resolved_top_k]:
            cloned = dict(item)
            cloned["retrieval_sources"] = list(item.get("retrieval_sources") or [])
            cloned["rerank_score"] = None
            cloned["reranked"] = False
            fallback_items.append(cloned)
        meta["kept_count"] = len(fallback_items)
        return fallback_items, meta

    meta["latency_ms"] = (time.perf_counter() - started) * 1000.0
    meta["reranked"] = True

    scored_items: list[dict[str, Any]] = []
    for item, score in zip(valid_candidates, scores):
        cloned = dict(item)
        cloned["retrieval_sources"] = list(item.get("retrieval_sources") or [])
        cloned["rerank_score"] = float(score)
        cloned["reranked"] = True
        scored_items.append(cloned)

    # Sort strictly by Cross-Encoder score descending, breaking ties by RRF, semantic, memory ID
    scored_items.sort(
        key=lambda entry: (
            entry["rerank_score"],
            entry.get("rrf_score") if entry.get("rrf_score") is not None else -1.0,
            entry.get("semantic_score") if entry.get("semantic_score") is not None else -1.0,
            entry["memory"].id,
        ),
        reverse=True,
    )

    if apply_threshold:
        scored_items = [
            entry for entry in scored_items if entry["rerank_score"] >= resolved_threshold
        ]

    final_items = scored_items[:resolved_top_k]
    meta["kept_count"] = len(final_items)
    logger.info(
        "Cross-Encoder reranked %d candidates -> %d kept in %.1f ms (threshold_applied=%s)",
        len(valid_candidates),
        len(final_items),
        meta["latency_ms"],
        apply_threshold,
    )
    return final_items, meta


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int | None = None,
    threshold: float | None = None,
    apply_threshold: bool = False,
    model_name: str | None = None,
    batch_size: int | None = None,
    reranker_model: Any | None = None,
    fallback_on_error: bool = True,
) -> list[dict[str, Any]]:
    """Rerank retrieved memory candidates using the Cross-Encoder model."""
    items, _ = rerank_candidates_with_meta(
        query=query,
        candidates=candidates,
        top_k=top_k,
        threshold=threshold,
        apply_threshold=apply_threshold,
        model_name=model_name,
        batch_size=batch_size,
        reranker_model=reranker_model,
        fallback_on_error=fallback_on_error,
    )
    return items
