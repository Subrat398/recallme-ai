"""Phase 6 Update 4 tests: Voice Conversation (STT, Offline TTS, Privacy, and RAG)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
import wave
import pytest

from components.voice_chat import submit_voice_question
from database.db import init_db
from services.audio_service import (
    get_wav_duration_seconds,
    transcribe_voice_recording,
    validate_voice_recording_bytes,
)
from services.llm_service import NO_MEMORY_RESPONSE, QUESTION_REWRITE_SYSTEM_PROMPT
from services.memory_service import create_memory, list_memories
from services.rag_service import list_chat_history, list_conversations
import services.tts_service as tts_mod
from services.tts_service import (
    TTSGenerationError,
    TTSUnavailableError,
    is_tts_available,
    prepare_text_for_speech,
    synthesize_speech_bytes,
)
from utils import config


def _make_wav_bytes(duration_seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    frames = max(0, int(duration_seconds * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


class _FakeWhisper:
    def __init__(self, text: str = "What course did Rahul recommend?", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.seen_paths: list[Path] = []

    def transcribe(self, audio_path: str) -> dict[str, object]:
        self.seen_paths.append(Path(audio_path))
        if self.error is not None:
            raise self.error
        return {"text": self.text, "language": "en"}


class _RoutedGeminiClient:
    def __init__(
        self,
        rewrite_map: dict[str, str] | None = None,
        answer_reply: str = "Rahul recommended Python for Everybody on Coursera.",
    ) -> None:
        self.rewrite_map = rewrite_map or {}
        self.answer_reply = answer_reply
        self.rewrite_calls: list[str] = []
        self.answer_calls: list[str] = []
        self.models = self

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        contents = str(kwargs.get("contents", ""))
        cfg = kwargs.get("config")
        sys_inst = str(getattr(cfg, "system_instruction", ""))
        if sys_inst == QUESTION_REWRITE_SYSTEM_PROMPT:
            self.rewrite_calls.append(contents)
            for trigger, rewritten in self.rewrite_map.items():
                if f"latest user question: {trigger.lower()}" in contents.lower():
                    return SimpleNamespace(text=rewritten)
            return SimpleNamespace(text="")
        self.answer_calls.append(contents)
        return SimpleNamespace(text=self.answer_reply)


@pytest.fixture()
def stores(tmp_path: Path) -> tuple[Path, Path, Path]:
    db_file = tmp_path / "voice_test.db"
    chroma_dir = tmp_path / "voice_chroma"
    uploads_dir = tmp_path / "voice_uploads"
    init_db(db_file)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return db_file, chroma_dir, uploads_dir


def test_voice_audio_validation_duration_and_empty_audio() -> None:
    """Validate WAV duration, empty bytes, corrupt headers, and size caps cleanly."""
    with pytest.raises(ValueError, match="empty"):
        validate_voice_recording_bytes("mic.wav", b"")

    with pytest.raises(ValueError, match="Invalid or corrupted WAV"):
        validate_voice_recording_bytes("mic.wav", b"NOT_A_WAV_HEADER" * 10)

    too_short = _make_wav_bytes(duration_seconds=0.05)
    with pytest.raises(ValueError, match="too short"):
        validate_voice_recording_bytes("short.wav", too_short, min_duration_seconds=0.3)

    too_long = _make_wav_bytes(duration_seconds=6.0, sample_rate=8000)
    with pytest.raises(ValueError, match="too long"):
        validate_voice_recording_bytes("long.wav", too_long, max_duration_seconds=5.0)

    # Oversized WAV exceeding max_size_mb rejected cleanly
    oversized = _make_wav_bytes(duration_seconds=36.0, sample_rate=16000)  # ~1.15 MB
    with pytest.raises(ValueError, match="exceeds"):
        validate_voice_recording_bytes(
            "big.wav",
            oversized,
            max_size_mb=1,
            max_duration_seconds=120.0,
        )

    valid_wav = _make_wav_bytes(duration_seconds=1.2)
    meta = validate_voice_recording_bytes("ok.wav", valid_wav)
    assert meta["extension"] == ".wav"
    assert get_wav_duration_seconds(valid_wav) == pytest.approx(1.2, abs=0.02)


def test_whisper_transcription_cleanup_errors_and_no_auto_save(
    stores: tuple[Path, Path, Path],
) -> None:
    """Whisper transcription must clean up temp files, handle errors, and not save recordings."""
    db_file, _, uploads_dir = stores
    wav = _make_wav_bytes(duration_seconds=1.0)
    fake_whisper = _FakeWhisper("What did Priya suggest for dinner?")

    tx = transcribe_voice_recording("mic.wav", wav, whisper_model=fake_whisper)
    assert tx["transcript"] == "What did Priya suggest for dinner?"
    assert tx["duration_seconds"] == pytest.approx(1.0, abs=0.02)
    # Temp audio file passed to Whisper must be unlinked after transcription
    assert len(fake_whisper.seen_paths) == 1
    assert not fake_whisper.seen_paths[0].exists()
    # Recording must NOT be automatically saved in SQLite memories or uploads/
    assert list_memories(db_path=db_file) == []
    assert list((uploads_dir / "audio").glob("*")) == [] if (uploads_dir / "audio").exists() else True

    # Empty speech output rejected clearly
    with pytest.raises(ValueError, match="No speech"):
        transcribe_voice_recording("mic.wav", wav, whisper_model=_FakeWhisper(text="   "))

    # Whisper runtime error wrapped clearly & temp cleaned
    err_whisper = _FakeWhisper(error=RuntimeError("decoder failed"))
    with pytest.raises(RuntimeError, match="Audio transcription failed"):
        transcribe_voice_recording("mic.wav", wav, whisper_model=err_whisper)
    assert not err_whisper.seen_paths[0].exists()


def test_offline_tts_generation_errors_and_disabled_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline TTS cleans markdown/temp dirs, rejects empty WAV frames, and respects disabled flags."""
    assert (
        prepare_text_for_speech("**Rahul** recommended [Python](https://example.com) `101`.")
        == "Rahul recommended Python 101."
    )

    monkeypatch.setattr(tts_mod.sys, "platform", "darwin")
    monkeypatch.setattr(tts_mod.shutil, "which", lambda name: "/usr/bin/say" if name == "say" else None)

    seen_out_paths: list[Path] = []

    def _fake_say_success(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        out_path = Path(cmd[cmd.index("-o") + 1])
        seen_out_paths.append(out_path)
        out_path.write_bytes(_make_wav_bytes(duration_seconds=0.8, sample_rate=22050))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(tts_mod.subprocess, "run", _fake_say_success)
    wav_out = synthesize_speech_bytes("Hello **RecallMe**!")
    assert wav_out[:4] == b"RIFF"
    assert len(seen_out_paths) == 1
    assert not seen_out_paths[0].exists()

    # 0-frame empty WAV returned by synthesizer must raise TTSGenerationError
    def _fake_say_empty_frames(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(_make_wav_bytes(duration_seconds=0.0))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(tts_mod.subprocess, "run", _fake_say_empty_frames)
    with pytest.raises(TTSGenerationError, match="0 audio frames"):
        synthesize_speech_bytes("Test response")

    # Subprocess error handled cleanly
    monkeypatch.setattr(
        tts_mod.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="audio failure"),
    )
    with pytest.raises(TTSGenerationError, match="audio failure"):
        synthesize_speech_bytes("Test response")

    # Disabled TTS mode
    monkeypatch.setattr(config, "VOICE_TTS_ENABLED", False)
    assert is_tts_available() is False
    with pytest.raises(TTSUnavailableError):
        synthesize_speech_bytes("Test response")


def test_voice_to_rag_continuity_isolation_and_fallback(
    stores: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voice turns share active conversation, rewrite follow-ups, keep grounding, and survive TTS errors."""
    db_file, chroma_dir, _ = stores
    import services.embedding_service as emb_mod
    import database.db as db_mod

    monkeypatch.setattr(db_mod, "DATABASE_PATH", db_file)
    monkeypatch.setattr(emb_mod, "CHROMA_DB_PATH", chroma_dir)

    create_memory(
        title="Coursera Recommendation",
        original_content="Rahul recommended Python for Everybody on Coursera.",
        category="Education",
        person="Rahul",
        tags="python, coursera",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    monkeypatch.setattr(tts_mod.sys, "platform", "darwin")
    monkeypatch.setattr(tts_mod.shutil, "which", lambda n: "/usr/bin/say" if n == "say" else None)
    monkeypatch.setattr(
        tts_mod.subprocess,
        "run",
        lambda cmd, **kw: (
            Path(cmd[cmd.index("-o") + 1]).write_bytes(_make_wav_bytes(0.5, 22050)),
            SimpleNamespace(returncode=0, stdout="", stderr=""),
        )[1],
    )

    gemini = _RoutedGeminiClient(
        rewrite_map={"Who recommended it?": "Who recommended Python for Everybody on Coursera?"},
        answer_reply="Rahul recommended Python for Everybody on Coursera.",
    )

    # Turn 1 via voice
    tx1 = transcribe_voice_recording(
        "q1.wav",
        _make_wav_bytes(1.0),
        whisper_model=_FakeWhisper("Which Python course on Coursera was recommended?"),
    )
    turn1 = submit_voice_question(
        transcript=tx1["transcript"],
        conversation_id=None,
        api_key="fake-key",
        llm_client=gemini,
    )
    resp1 = turn1["rag_response"]
    assert resp1.found is True
    assert resp1.conversation_id is not None
    assert turn1["tts_audio"] is not None
    assert len(list_memories(db_path=db_file)) == 1  # Voice question did NOT auto-create memory

    # Turn 2 follow-up continues the SAME active conversation
    turn2 = submit_voice_question(
        transcript="Who recommended it?",
        conversation_id=resp1.conversation_id,
        api_key="fake-key",
        llm_client=gemini,
    )
    resp2 = turn2["rag_response"]
    assert resp2.conversation_id == resp1.conversation_id
    assert resp2.was_rewritten is True
    assert resp2.rewritten_question == "Who recommended Python for Everybody on Coursera?"
    assert len(list_conversations(db_path=db_file)) == 1
    assert len(list_chat_history(conversation_id=resp1.conversation_id, db_path=db_file)) == 2

    # Unrelated question in a fresh conversation (isolated + exact fallback + 0 grounded calls)
    before_calls = len(gemini.answer_calls)
    miss = submit_voice_question(
        transcript="What is my scuba license expiration date?",
        conversation_id=None,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert miss["rag_response"].found is False
    assert miss["rag_response"].answer == NO_MEMORY_RESPONSE
    assert len(gemini.answer_calls) == before_calls

    # TTS failure keeps RAG text response intact
    monkeypatch.setattr(
        tts_mod.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="tts crashed"),
    )
    tts_fail_turn = submit_voice_question(
        transcript="Which Python course on Coursera was recommended?",
        conversation_id=resp1.conversation_id,
        api_key="fake-key",
        llm_client=gemini,
    )
    assert tts_fail_turn["rag_response"].found is True
    assert tts_fail_turn["tts_audio"] is None
    assert tts_fail_turn["tts_error"] is not None


def test_streamlit_voice_ui_and_disabled_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Voice Mode UI flow (transcript edit -> send -> play/stop -> text chat) and disabled toggle."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import services.llm_service as llm_module
    import utils.config as config_module

    test_db = tmp_path / "ui_voice.db"
    test_chroma = tmp_path / "ui_voice_chroma"
    test_uploads = tmp_path / "ui_voice_uploads"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setattr(config_module, "UPLOADS_DIR", test_uploads)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-voice-ui-key")
    monkeypatch.setattr(config_module, "GEMINI_API_KEY", "fake-voice-ui-key")

    create_memory(
        title="Book Note",
        original_content="Want to buy Designing Data-Intensive Applications by Martin Kleppmann.",
        category="Shopping",
        tags="book, systems",
    )

    monkeypatch.setattr(
        llm_module.genai,
        "Client",
        lambda api_key, **kwargs: _RoutedGeminiClient(
            rewrite_map={"Who wrote it?": "Who wrote Designing Data-Intensive Applications?"},
            answer_reply="Martin Kleppmann wrote Designing Data-Intensive Applications.",
        ),
    )
    monkeypatch.setattr(tts_mod.sys, "platform", "darwin")
    monkeypatch.setattr(tts_mod.shutil, "which", lambda n: "/usr/bin/say" if n == "say" else None)
    monkeypatch.setattr(
        tts_mod.subprocess,
        "run",
        lambda cmd, **kw: (
            Path(cmd[cmd.index("-o") + 1]).write_bytes(_make_wav_bytes(0.4, 22050)),
            SimpleNamespace(returncode=0, stdout="", stderr=""),
        )[1],
    )

    # 1. Voice disabled hides voice toggle button while preserving text chat
    monkeypatch.setattr(config_module, "VOICE_ENABLED", False)
    at_off = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at_off.run()
    assert not at_off.exception
    assert not any(b.key == "toggle_voice_mode_btn" for b in at_off.button)
    assert len(at_off.get("audio_input")) == 0

    # 2. Voice enabled -> never auto-activates mic in text mode -> toggle into Voice Mode
    monkeypatch.setattr(config_module, "VOICE_ENABLED", True)
    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    assert not at.exception
    assert len(at.get("audio_input")) == 0

    voice_btn = [b for b in at.button if b.key == "toggle_voice_mode_btn"][0]
    voice_btn.click().run()
    assert not at.exception
    assert any(b.key == "voice_return_text_btn" for b in at.button)
    # st.audio_input renders idle (None value), and no st.audio playback runs automatically
    assert len(at.get("audio_input")) == 1
    assert at.get("audio_input")[0].value is None
    assert len(at.get("audio")) == 0

    # Turn 1: Edit transcript box cleanly and submit
    tx_area = [ta for ta in at.text_area if ta.key == "voice_draft_transcript"][0]
    tx_area.set_value("Which book did I want to buy?").run()
    submit_btn = [b for b in at.button if b.key == "voice_submit_btn"][0]
    submit_btn.click().run()
    assert not at.exception
    assert "Designing Data-Intensive Applications" in "\n".join(m.value for m in at.markdown)
    assert len(list_conversations(db_path=test_db)) == 1
    assert len(list_chat_history(db_path=test_db)) == 1
    # Ordinary voice query must NOT automatically create a memory
    assert len(list_memories(db_path=test_db)) == 1
    assert len(at.get("audio")) == 1
    assert any(b.key and b.key.startswith("voice_stop_") for b in at.button)

    # Stop Audio -> playback widget disappears cleanly
    stop_btn = [b for b in at.button if b.key and b.key.startswith("voice_stop_")][0]
    stop_btn.click().run()
    assert not at.exception
    assert not any(b.key and b.key.startswith("voice_stop_") for b in at.button)
    assert len(at.get("audio")) == 0

    # Click Play Response -> playback renders again cleanly
    play_btn = [b for b in at.button if b.key and b.key.startswith("voice_play_")][0]
    play_btn.click().run()
    assert not at.exception
    assert len(at.get("audio")) == 1

    # Turn 2 follow-up inside Voice Mode rewrites query and stays in SAME conversation
    tx_area2 = [ta for ta in at.text_area if ta.key == "voice_draft_transcript"][0]
    tx_area2.set_value("Who wrote it?").run()
    submit_btn2 = [b for b in at.button if b.key == "voice_submit_btn"][0]
    submit_btn2.click().run()
    assert not at.exception
    assert len(list_conversations(db_path=test_db)) == 1
    assert len(list_chat_history(db_path=test_db)) == 2
    assert "Searched as: Who wrote Designing Data-Intensive Applications?" in "\n".join(
        c.value for c in at.caption
    )

    # Explicit Save as Audio Memory works ONLY when user explicitly saves
    at.session_state["voice_pending_audio_bytes"] = _make_wav_bytes(0.8)
    at.session_state["voice_pending_filename"] = "book_memo.wav"
    tx_area3 = [ta for ta in at.text_area if ta.key == "voice_draft_transcript"][0]
    tx_area3.set_value("Remember Clean Code next month.").run()
    save_mem_btn = [b for b in at.button if b.key == "voice_save_memory_btn"][0]
    save_mem_btn.click().run()
    assert not at.exception
    assert len(list_memories(db_path=test_db)) == 2
    assert len(list((test_uploads / "audio").glob("*.wav"))) == 1

    # Return to Text Chat preserving conversation history
    ret_btn = [b for b in at.button if b.key == "voice_return_text_btn"][0]
    ret_btn.click().run()
    assert not at.exception
    assert "Designing Data-Intensive Applications" in "\n".join(m.value for m in at.markdown)
