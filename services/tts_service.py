"""Offline local Text-to-Speech (TTS) engine for macOS & Apple Silicon."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import wave

from utils import config
from utils.helpers import clean_whitespace, truncate_text

logger = logging.getLogger(__name__)


class TTSError(RuntimeError):
    """Base error raised when local Text-to-Speech synthesis fails."""


class TTSUnavailableError(TTSError):
    """Raised when no supported local TTS engine is available or TTS is disabled."""


class TTSGenerationError(TTSError):
    """Raised when local TTS synthesis produces invalid or empty audio."""


def prepare_text_for_speech(text: str, max_chars: int = 1200) -> str:
    """Convert Markdown assistant prose into clean spoken plain text."""
    cleaned = clean_whitespace(text)
    if not cleaned:
        return ""

    # Replace markdown links [label](url) with label and strip bare URLs/formatting tokens
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted. ", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"[*_~#>]+", " ", cleaned)
    cleaned = " ".join(cleaned.split())
    return truncate_text(cleaned, max_chars=max_chars)


def resolve_tts_engine(engine: str | None = None) -> str | None:
    """Return the active local TTS backend ('say' or 'pyttsx3') or None if unavailable."""
    requested = (engine or config.VOICE_TTS_ENGINE or "auto").strip().lower()
    has_say = sys.platform == "darwin" and bool(shutil.which("say"))

    if requested == "say":
        return "say" if has_say else None
    if requested == "pyttsx3":
        try:
            import pyttsx3  # noqa: F401
        except Exception:
            return None
        return "pyttsx3"
    if requested == "auto":
        if has_say:
            return "say"
        try:
            import pyttsx3  # noqa: F401

            return "pyttsx3"
        except Exception:
            return None
    return None


def is_tts_available(engine: str | None = None) -> bool:
    """Return True if TTS is enabled and at least one local backend is installed."""
    if not config.VOICE_TTS_ENABLED:
        return False
    return resolve_tts_engine(engine) is not None


def _validate_generated_wav(wav_path: Path) -> bytes:
    """Ensure generated WAV output contains genuine non-empty PCM frames."""
    if not wav_path.exists() or wav_path.stat().st_size < 44:
        raise TTSGenerationError("Local TTS produced an empty audio file.")
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nframes = wf.getnframes()
    except wave.Error as exc:
        raise TTSGenerationError(f"Invalid WAV audio produced by TTS: {exc}") from exc

    if nframes <= 0:
        raise TTSGenerationError(
            "Local speech synthesizer returned 0 audio frames."
        )
    return wav_path.read_bytes()


def _synthesize_with_macos_say(
    spoken_text: str,
    out_wav: Path,
    voice: str,
    rate: int,
) -> bytes:
    """Synthesize offline 22.05 kHz PCM WAV audio via macOS built-in 'say' command."""
    cmd = [
        "say",
        "--data-format=LEI16@22050",
        "-r",
        str(max(90, min(320, int(rate)))),
    ]
    if voice:
        cmd.extend(["-v", voice])
    cmd.extend(["-o", str(out_wav), spoken_text])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
    except Exception as exc:
        raise TTSGenerationError(f"macOS speech synthesis failed: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or f"exit code {proc.returncode}"
        raise TTSGenerationError(f"macOS speech synthesis exited with error: {detail}")

    return _validate_generated_wav(out_wav)


def _synthesize_with_pyttsx3(
    spoken_text: str,
    out_wav: Path,
    voice: str,
    rate: int,
) -> bytes:
    """Synthesize offline WAV audio via pyttsx3 fallback."""
    try:
        import pyttsx3

        engine_obj = pyttsx3.init()
        engine_obj.setProperty("rate", max(90, min(320, int(rate))))
        if voice:
            engine_obj.setProperty("voice", voice)
        engine_obj.save_to_file(spoken_text, str(out_wav))
        engine_obj.runAndWait()
    except Exception as exc:
        raise TTSGenerationError(f"pyttsx3 synthesis failed: {exc}") from exc

    return _validate_generated_wav(out_wav)


def synthesize_speech_bytes(
    text: str,
    engine: str | None = None,
    voice: str | None = None,
    rate: int | None = None,
    max_chars: int = 1200,
) -> bytes:
    """Generate offline playable WAV bytes for text cleanly inside a self-cleaning temp dir."""
    if not config.VOICE_TTS_ENABLED:
        raise TTSUnavailableError("Voice TTS output is disabled in configuration.")

    spoken_text = prepare_text_for_speech(text, max_chars=max_chars)
    if not spoken_text:
        raise ValueError("Cannot synthesize speech from empty response text.")

    active_engine = resolve_tts_engine(engine)
    if active_engine is None:
        raise TTSUnavailableError(
            "No offline TTS engine is available on this system."
        )

    resolved_voice = (voice if voice is not None else config.VOICE_TTS_VOICE).strip()
    resolved_rate = int(rate if rate is not None else config.VOICE_TTS_RATE)

    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "tts_response.wav"
        if active_engine == "say":
            audio_bytes = _synthesize_with_macos_say(
                spoken_text, wav_path, voice=resolved_voice, rate=resolved_rate
            )
        else:
            audio_bytes = _synthesize_with_pyttsx3(
                spoken_text, wav_path, voice=resolved_voice, rate=resolved_rate
            )

    logger.info(
        "Generated %d bytes of offline TTS audio via '%s'",
        len(audio_bytes),
        active_engine,
    )
    return audio_bytes
