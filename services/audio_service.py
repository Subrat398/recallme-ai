"""Voice-to-text transcription and audio memory service using OpenAI Whisper."""

from __future__ import annotations

from functools import lru_cache
import io
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import wave

from database.models import Memory
from services.memory_service import create_memory
from utils import config
from utils.helpers import (
    clean_whitespace,
    format_relative_storage_path,
    generate_fallback_summary,
    save_upload_bytes,
    suggest_category,
    suggest_title_from_text,
    validate_upload,
)


def _ensure_ffmpeg_on_path() -> None:
    """Ensure Homebrew ffmpeg locations are discoverable on macOS."""
    if shutil.which("ffmpeg"):
        return
    for candidate_dir in ("/opt/homebrew/bin", "/usr/local/bin"):
        if (Path(candidate_dir) / "ffmpeg").exists():
            os.environ["PATH"] = f"{candidate_dir}{os.pathsep}{os.environ.get('PATH', '')}"
            return


def validate_audio_bytes(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int | None = None,
) -> str:
    """Validate audio extension, size, and basic container header signatures."""
    ext = validate_upload(
        filename=filename,
        file_bytes=file_bytes,
        allowed_extensions=config.ALLOWED_AUDIO_EXTENSIONS,
        max_size_mb=max_size_mb,
    )

    if ext == ".wav":
        if len(file_bytes) < 44 or not (
            file_bytes[:4] == b"RIFF" and file_bytes[8:12] == b"WAVE"
        ):
            raise ValueError("Invalid or corrupted WAV audio file.")
    elif ext == ".mp3":
        has_id3 = file_bytes[:3] == b"ID3"
        has_sync = len(file_bytes) >= 2 and file_bytes[0] == 0xFF and (file_bytes[1] & 0xE0) == 0xE0
        if not (has_id3 or has_sync):
            raise ValueError("Invalid or corrupted MP3 audio file.")
    elif ext == ".m4a":
        if len(file_bytes) < 12 or file_bytes[4:8] != b"ftyp":
            raise ValueError("Invalid or corrupted M4A audio file.")

    return ext


def get_wav_duration_seconds(file_bytes: bytes) -> float:
    """Measure exact PCM duration in seconds from WAV bytes cleanly in memory."""
    try:
        with wave.open(io.BytesIO(file_bytes), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
    except wave.Error as exc:
        raise ValueError(f"Invalid or corrupted WAV audio recording: {exc}") from exc

    if rate <= 0:
        raise ValueError("WAV recording has an invalid sample rate.")
    return float(frames) / float(rate)


def validate_voice_recording_bytes(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int | None = None,
    min_duration_seconds: float | None = None,
    max_duration_seconds: float | None = None,
) -> dict[str, Any]:
    """Validate microphone recording format, file size, and duration cleanly."""
    resolved_max_mb = (
        max_size_mb if max_size_mb is not None else config.VOICE_MAX_UPLOAD_SIZE_MB
    )
    resolved_min_dur = float(
        min_duration_seconds
        if min_duration_seconds is not None
        else config.VOICE_MIN_DURATION_SECONDS
    )
    resolved_max_dur = float(
        max_duration_seconds
        if max_duration_seconds is not None
        else config.VOICE_MAX_DURATION_SECONDS
    )

    ext = validate_audio_bytes(filename, file_bytes, max_size_mb=resolved_max_mb)
    duration: float | None = None
    if ext == ".wav":
        duration = get_wav_duration_seconds(file_bytes)
        if duration <= 0.0:
            raise ValueError("Recording is empty. Check microphone access and try again.")
        if duration < resolved_min_dur:
            raise ValueError(
                f"Recording is too short ({duration:.2f}s). "
                f"Speak for at least {resolved_min_dur:.1f}s."
            )
        if duration > resolved_max_dur:
            raise ValueError(
                f"Recording is too long ({duration:.1f}s). "
                f"Maximum allowed voice question length is {resolved_max_dur:.0f}s."
            )

    return {
        "extension": ext,
        "size_bytes": len(file_bytes),
        "duration_seconds": duration,
    }


def transcribe_voice_recording(
    filename: str,
    file_bytes: bytes,
    model_name: str | None = None,
    whisper_model: Any | None = None,
    max_size_mb: int | None = None,
    min_duration_seconds: float | None = None,
    max_duration_seconds: float | None = None,
) -> dict[str, Any]:
    """Validate and transcribe a transient microphone recording without saving files or memories."""
    meta = validate_voice_recording_bytes(
        filename=filename,
        file_bytes=file_bytes,
        max_size_mb=max_size_mb,
        min_duration_seconds=min_duration_seconds,
        max_duration_seconds=max_duration_seconds,
    )
    res = transcribe_audio_bytes(
        filename=filename,
        file_bytes=file_bytes,
        model_name=model_name,
        whisper_model=whisper_model,
        max_size_mb=max_size_mb if max_size_mb is not None else config.VOICE_MAX_UPLOAD_SIZE_MB,
    )
    return {
        "transcript": res["transcript"],
        "language": res["language"],
        "duration_seconds": meta["duration_seconds"],
    }


@lru_cache(maxsize=2)
def get_whisper_model(model_name: str = config.WHISPER_MODEL) -> Any:
    """Load and cache the local OpenAI Whisper model."""
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError(
            "Local Whisper audio transcription is unavailable in lightweight cloud mode."
        ) from exc

    _ensure_ffmpeg_on_path()
    return whisper.load_model(model_name)


def transcribe_audio_bytes(
    filename: str,
    file_bytes: bytes,
    model_name: str | None = None,
    whisper_model: Any | None = None,
    max_size_mb: int | None = None,
) -> dict[str, Any]:
    """Validate an uploaded audio file, transcribe it with Whisper, and clean up temp files."""
    ext = validate_audio_bytes(filename, file_bytes, max_size_mb=max_size_mb)
    _ensure_ffmpeg_on_path()

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
            tmp_file.write(file_bytes)
            tmp_path = Path(tmp_file.name)

        active_model = (
            whisper_model
            if whisper_model is not None
            else get_whisper_model(model_name or config.WHISPER_MODEL)
        )
        result = active_model.transcribe(str(tmp_path))
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Audio transcription failed: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    transcript = clean_whitespace(str((result or {}).get("text", "")))
    if not transcript:
        raise ValueError(
            "No speech could be transcribed from this audio file. "
            "Try a clearer recording or edit the transcript manually."
        )

    return {
        "transcript": transcript,
        "language": str((result or {}).get("language", "")),
        "suggested_title": suggest_title_from_text(transcript, fallback_filename=filename),
        "suggested_summary": generate_fallback_summary(transcript),
        "suggested_category": suggest_category(transcript, filename),
    }


def save_audio_memory(
    filename: str,
    file_bytes: bytes,
    title: str,
    transcript: str,
    category: str = "Important Information",
    person: str = "",
    tags: str | list[str] | None = None,
    summary: str | None = None,
    entities: dict[str, list[str]] | None = None,
    auto_enrich: bool | None = None,
    llm_client: Any | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    uploads_dir: Path | None = None,
    max_size_mb: int | None = None,
) -> Memory:
    """Persist the uploaded audio file, transcript, SQLite record, and ChromaDB index."""
    validate_audio_bytes(filename, file_bytes, max_size_mb=max_size_mb)

    cleaned_transcript = clean_whitespace(transcript)
    if not cleaned_transcript:
        raise ValueError("Transcript cannot be empty before saving an audio memory.")

    saved_path = save_upload_bytes(
        filename=filename,
        file_bytes=file_bytes,
        subdir="audio",
        uploads_dir=uploads_dir,
    )
    rel_path = format_relative_storage_path(saved_path)
    original_record = f"Audio file: {rel_path}\n\nOriginal transcript:\n{cleaned_transcript}"

    try:
        return create_memory(
            title=title,
            original_content=original_record,
            extracted_text=cleaned_transcript,
            summary=summary,
            category=category,
            person=person,
            tags=tags,
            entities=entities,
            auto_enrich=auto_enrich,
            llm_client=llm_client,
            source_type="audio",
            db_path=db_path,
            chroma_dir=chroma_dir,
        )
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise
