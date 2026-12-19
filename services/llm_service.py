"""LLM provider wrapper for RecallMe AI using the official Google GenAI SDK."""

from __future__ import annotations

import os
import re
import socket
from typing import Any

from google import genai
from google.genai import types

from utils import config


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM provider or API key is missing or invalid."""


class LLMServiceError(RuntimeError):
    """Base error raised when a Gemini API request fails or returns empty text."""


class LLMNetworkError(LLMServiceError):
    """Raised on DNS resolution, network connectivity, or timeout failures."""


class LLMAuthError(LLMServiceError):
    """Raised when the Gemini API key is rejected or unauthorized."""


class LLMQuotaError(LLMServiceError):
    """Raised when Gemini API quota or rate limits are exceeded."""


class LLMModelNotFoundError(LLMServiceError):
    """Raised when the configured Gemini model is unavailable or deprecated."""


NO_MEMORY_RESPONSE = "I couldn't find this information in your saved memories."

GROUNDED_SYSTEM_PROMPT = f"""You are RecallMe AI, a strictly grounded personal memory assistant.

Rules you MUST follow:
1. Answer the user's question ONLY using the provided saved memory excerpts.
2. NEVER invent memories, people, dates, recommendations, deadlines, or outside facts.
3. Do NOT assume or extrapolate beyond what is explicitly written in the retrieved memories.
4. Previous AI answers and chat history are NEVER verified memories; rely strictly on Saved Memory Context below.
5. If the retrieved memories do not contain enough information to answer the question, respond with this exact sentence and nothing else:
{NO_MEMORY_RESPONSE}
6. Keep your answer clear, concise, and easy to understand. Mention relevant memory titles or dates when helpful.
7. For personal history or timeline questions, clearly distinguish explicit Event Dates (exact, month, year, or unknown) from when the memory was saved, order events chronologically when asked, and never invent missing dates or historical events.
8. Distinguish direct facts from inferred or multi-hop relationships. Never present low-confidence inferences as confirmed facts, and explicitly mention when part of the answer could not be established from saved memories.
"""

QUESTION_REWRITE_SYSTEM_PROMPT = """You are a query-rewriting assistant for a personal memory search system.

Your ONLY job is to rewrite ambiguous follow-up questions into clear, standalone retrieval queries using the active conversation history.

Strict Rules:
1. Resolve pronouns and vague references ("it", "its", "that", "these", "those", "he", "him", "his", "she", "her", "they", "them", "there", etc.) using explicit names, entities, or topics from the recent conversation turns.
2. Keep the user's question intent exact. Do NOT answer the question.
3. NEVER invent people, dates, courses, projects, or facts not present in the question or recent conversation turns.
4. If the question is already standalone and clear without needing prior turns, return the original question unchanged.
5. Output ONLY a single concise standalone question or query with no quotes, markdown, or explanation.
"""

_FOLLOWUP_REFERENT_WORDS: frozenset[str] = frozenset(
    {
        "it", "its", "it's", "this", "that", "these", "those",
        "they", "them", "their", "theirs",
        "he", "him", "his", "she", "her", "hers",
        "there", "one", "ones", "same", "such", "above",
        "previous", "earlier", "latter", "former", "else", "more", "another",
    }
)

_FOLLOWUP_PREFIXES: tuple[str, ...] = (
    "and ",
    "so ",
    "what about ",
    "how about ",
    "tell me more",
    "which of ",
    "which ones",
    "any other",
    "what else",
)

_DEFINITE_BACKREF_PHRASES: tuple[str, ...] = (
    "the person",
    "the course",
    "the project",
    "the technology",
    "the tool",
    "the book",
    "the meeting",
    "the friend",
    "previously",
    "after completing",
    "from before",
)


def _resolve_gemini_settings(
    api_key: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> tuple[str, str]:
    """Validate provider configuration and return (api_key, model_name)."""
    resolved_provider = (
        provider if provider is not None else os.getenv("LLM_PROVIDER", config.LLM_PROVIDER)
    ).strip().lower()
    if resolved_provider != "gemini":
        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER '{resolved_provider}'. Set LLM_PROVIDER=gemini in .env."
        )

    resolved_key = (
        api_key
        if api_key is not None
        else (os.getenv("GEMINI_API_KEY", "").strip() or config.GEMINI_API_KEY)
    )
    if not resolved_key or resolved_key == "your_gemini_api_key_here":
        raise LLMConfigurationError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env and add your Gemini API key."
        )

    resolved_model = (
        model
        if model is not None
        else (os.getenv("GEMINI_MODEL", "").strip() or config.GEMINI_MODEL)
    )
    return resolved_key, resolved_model


def _classify_gemini_error(exc: Exception, model_name: str) -> LLMServiceError:
    """Map low-level network/SDK exceptions to clear, actionable error categories."""
    if isinstance(exc, LLMServiceError):
        return exc

    msg = str(exc)
    lower = msg.lower()

    # Walk exception chain to catch socket.gaierror / DNS / connection issues reliably
    chain: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in chain:
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__

    is_network = any(
        isinstance(err, (socket.gaierror, TimeoutError, ConnectionError))
        for err in chain
    ) or any(
        token in lower
        for token in (
            "errno 8",
            "nodename nor servname",
            "name or service not known",
            "temporary failure in name resolution",
            "failed to establish a new connection",
            "connecterror",
            "connection refused",
            "timed out",
            "network is unreachable",
        )
    )
    if is_network:
        return LLMNetworkError(
            "Network/DNS error reaching the Gemini API (generativelanguage.googleapis.com). "
            "Check your internet connection, VPN/firewall, or ensure Streamlit is not running "
            f"inside an offline sandbox. Details: {msg}"
        )

    if any(
        token in lower
        for token in ("401", "403", "api_key_invalid", "api key not valid", "permission_denied", "unauthorized")
    ):
        return LLMAuthError(
            "Gemini API rejected the configured GEMINI_API_KEY (authentication/permission error). "
            f"Verify your key in .env. Details: {msg}"
        )

    if any(
        token in lower
        for token in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")
    ):
        return LLMQuotaError(
            f"Gemini API quota or rate limit exceeded. Wait and try again or check billing. Details: {msg}"
        )

    if any(
        token in lower
        for token in ("404", "not_found", "no longer available", "is not found for api version")
    ):
        return LLMModelNotFoundError(
            f"Configured Gemini model '{model_name}' was not found or is no longer available. "
            f"Update GEMINI_MODEL in .env (for example, gemini-3.5-flash-lite). Details: {msg}"
        )

    return LLMServiceError(f"Gemini API error: {msg}")


def _create_client(
    api_key: str | None = None,
    model: str | None = None,
    client: Any | None = None,
    timeout_ms: int = 30000,
) -> tuple[Any, str]:
    """Resolve configuration and return (active_client, resolved_model)."""
    resolved_key, resolved_model = _resolve_gemini_settings(api_key=api_key, model=model)
    active_client = (
        client
        if client is not None
        else genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
    )
    return active_client, resolved_model


def needs_question_rewrite(question: str, has_history: bool) -> bool:
    """Return True when a question in an active conversation contains follow-up cues."""
    if not has_history or not question or not question.strip():
        return False
    lowered = " ".join(question.strip().lower().split())
    if any(lowered.startswith(prefix) for prefix in _FOLLOWUP_PREFIXES):
        return True
    if any(phrase in lowered for phrase in _DEFINITE_BACKREF_PHRASES):
        return True
    words = re.findall(r"[a-z0-9_']+", lowered)
    if not words:
        return False
    if any(w in _FOLLOWUP_REFERENT_WORDS for w in words):
        return True
    # Very brief elliptical follow-ups (e.g., "Any deadline?", "When exactly?", "Why?")
    return len(words) <= 3


def build_rewrite_prompt(question: str, conversation_context: str) -> str:
    """Format bounded active conversation history and follow-up question for rewriting."""
    return (
        "Active Conversation History (for reference resolution only — NOT verified facts):\n"
        f"{conversation_context.strip()}\n\n"
        f"Latest User Question: {question.strip()}\n\n"
        "Standalone Retrieval Question:"
    )


def rewrite_followup_question(
    question: str,
    conversation_context: str,
    api_key: str | None = None,
    model: str | None = None,
    client: Any | None = None,
) -> str:
    """Rewrite a conversational follow-up question into a standalone retrieval query."""
    cleaned_q = " ".join((question or "").split())
    if not cleaned_q:
        raise ValueError("Question cannot be empty.")
    if not conversation_context or not conversation_context.strip():
        return cleaned_q

    prompt = build_rewrite_prompt(cleaned_q, conversation_context)
    active_client, resolved_model = _create_client(
        api_key=api_key,
        model=model,
        client=client,
        timeout_ms=20000,
    )
    try:
        response = active_client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=QUESTION_REWRITE_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=128,
            ),
        )
    except LLMConfigurationError:
        raise
    except Exception as exc:
        raise _classify_gemini_error(exc, model_name=resolved_model) from exc

    rewritten = (getattr(response, "text", None) or "").strip()
    if len(rewritten) >= 2 and rewritten[0] == rewritten[-1] and rewritten[0] in ('"', "'"):
        rewritten = rewritten[1:-1].strip()
    rewritten = " ".join(rewritten.split())

    if not rewritten or len(rewritten) > max(260, len(cleaned_q) * 5):
        return cleaned_q
    return rewritten


def build_rag_prompt(
    question: str,
    context_blocks: list[str],
    clarified_question: str | None = None,
    evidence_guidance: str | None = None,
) -> str:
    """Format retrieved memory excerpts, optional evidence guidance, and the user's question."""
    joined_context = "\n\n---\n\n".join(context_blocks)
    clarification = ""
    if clarified_question and clarified_question.strip() != question.strip():
        clarification = (
            f"Resolved Query Intent (from active conversation references only): "
            f"{clarified_question.strip()}\n"
        )
    evidence_section = ""
    if evidence_guidance and evidence_guidance.strip():
        evidence_section = f"\nEvidence & Reasoning Verification:\n{evidence_guidance.strip()}\n"
    return (
        "Saved Memory Context:\n"
        f"{joined_context}\n\n"
        f"{clarification}"
        f"{evidence_section}"
        f"User Question: {question.strip()}\n\n"
        "Answer based strictly on the Saved Memory Context above:"
    )


def generate_grounded_answer(
    question: str,
    context_blocks: list[str],
    api_key: str | None = None,
    model: str | None = None,
    client: Any | None = None,
    clarified_question: str | None = None,
    evidence_guidance: str | None = None,
) -> str:
    """Call Gemini to answer a question strictly from retrieved memory excerpts."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if not context_blocks:
        return NO_MEMORY_RESPONSE

    prompt = build_rag_prompt(
        question,
        context_blocks,
        clarified_question=clarified_question,
        evidence_guidance=evidence_guidance,
    )
    active_client, resolved_model = _create_client(
        api_key=api_key,
        model=model,
        client=client,
        timeout_ms=30000,
    )

    try:
        response = active_client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=GROUNDED_SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
    except LLMConfigurationError:
        raise
    except Exception as exc:
        raise _classify_gemini_error(exc, model_name=resolved_model) from exc

    answer_text = (getattr(response, "text", None) or "").strip()
    if not answer_text:
        raise LLMServiceError("Gemini returned an empty response.")

    return answer_text


def check_gemini_connection(
    api_key: str | None = None,
    model: str | None = None,
    client: Any | None = None,
) -> tuple[bool, str]:
    """Test live Gemini connectivity without ever returning or logging the API key."""
    try:
        active_client, resolved_model = _create_client(
            api_key=api_key,
            model=model,
            client=client,
            timeout_ms=15000,
        )
        response = active_client.models.generate_content(
            model=resolved_model,
            contents="Reply with OK",
            config=types.GenerateContentConfig(max_output_tokens=8),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return False, "Connected to Gemini, but received an empty response."
        return True, f"Connected successfully to {resolved_model}."
    except LLMConfigurationError as exc:
        return False, str(exc)
    except Exception as exc:
        classified = _classify_gemini_error(exc, model_name=model or config.GEMINI_MODEL)
        return False, str(classified)
