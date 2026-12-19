"""Dark-mode Voice Conversation UI component for Ask RecallMe AI (Phase 6 Update 4)."""

from __future__ import annotations

import hashlib
import html
from typing import Any, Callable

import streamlit as st

from components.theme import COLORS, svg_icon
from services.audio_service import save_audio_memory, transcribe_voice_recording
from services.rag_service import (
    SourceReference,
    ask_recallme,
    list_chat_history,
)
from services.tts_service import (
    TTSError,
    is_tts_available,
    synthesize_speech_bytes,
)
from utils import config
from utils.helpers import suggest_category


def _init_voice_state() -> None:
    """Ensure all transient voice session-state keys exist cleanly."""
    defaults: dict[str, Any] = {
        "voice_recorder_nonce": 0,
        "voice_last_digest": None,
        "voice_draft_transcript": "",
        "voice_last_duration": None,
        "voice_transcription_error": None,
        "voice_pending_audio_bytes": None,
        "voice_pending_filename": "voice_question.wav",
        "voice_tts_audio_cache": {},
        "voice_playing_chat_id": None,
        "voice_tts_error": None,
        "voice_saved_notice": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_transient_recording() -> None:
    """Purge any temporary recorded audio and reset the draft transcript."""
    st.session_state.voice_recorder_nonce = int(
        st.session_state.get("voice_recorder_nonce", 0)
    ) + 1
    st.session_state.voice_last_digest = None
    st.session_state.voice_draft_transcript = ""
    st.session_state.voice_last_duration = None
    st.session_state.voice_transcription_error = None
    st.session_state.voice_pending_audio_bytes = None
    st.session_state.voice_saved_notice = None


def submit_voice_question(
    transcript: str,
    conversation_id: int | None = None,
    top_k: int | None = None,
    min_score: float = 0.25,
    synthesize_tts: bool = True,
    whisper_clean: bool = True,
    llm_client: Any | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Send recognized text into contextual RAG and optionally synthesize offline TTS."""
    question_text = " ".join((transcript or "").split()) if whisper_clean else transcript
    rag_response = ask_recallme(
        question=question_text,
        top_k=top_k,
        min_score=min_score,
        conversation_id=conversation_id,
        api_key=api_key,
        llm_client=llm_client,
    )

    tts_audio: bytes | None = None
    tts_error: str | None = None
    if (
        synthesize_tts
        and not rag_response.error
        and rag_response.answer
        and config.VOICE_TTS_ENABLED
    ):
        try:
            tts_audio = synthesize_speech_bytes(rag_response.answer)
        except (TTSError, ValueError) as exc:
            tts_error = str(exc)

    return {
        "rag_response": rag_response,
        "tts_audio": tts_audio,
        "tts_error": tts_error,
    }


def _switch_to_text_chat() -> None:
    """Return to text chat while purging transient un-submitted recordings."""
    _reset_transient_recording()
    st.session_state.chat_input_mode = "text"


def _stop_tts_playback() -> None:
    """Stop active audio playback cleanly."""
    st.session_state.voice_playing_chat_id = None


def _play_tts_for_message(chat_id: int, answer_text: str) -> None:
    """Generate offline TTS bytes if needed and activate playback for chat_id."""
    cache: dict[int, bytes] = st.session_state.voice_tts_audio_cache
    st.session_state.voice_tts_error = None
    if chat_id not in cache:
        try:
            cache[chat_id] = synthesize_speech_bytes(answer_text)
        except (TTSError, ValueError) as exc:
            st.session_state.voice_tts_error = str(exc)
            st.session_state.voice_playing_chat_id = None
            return
    st.session_state.voice_playing_chat_id = chat_id


def render_voice_chat(
    render_sources_fn: Callable[[list[SourceReference]], None],
    key_ready: bool,
) -> None:
    """Render the dark-mode Voice Conversation experience inside Ask RecallMe AI."""
    _init_voice_state()
    if st.session_state.pop("voice_reset_pending", False):
        _reset_transient_recording()

    if not config.VOICE_ENABLED:
        st.info("Voice conversation is disabled in configuration (`VOICE_ENABLED=false`).")
        st.button(
            "Return to Text Chat",
            key="voice_disabled_return_btn",
            icon=":material/chat:",
            on_click=_switch_to_text_chat,
        )
        return

    active_conv_id = st.session_state.get("active_conversation_id")

    # Genuine Voice Status & Controls Container
    with st.container(border=True):
        top_l, top_r = st.columns([3, 1.3], vertical_alignment="center")
        with top_l:
            mic_svg = svg_icon("audio", size=18, color=COLORS["accent"])
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:0.45rem;"
                f"font-weight:700;font-size:1.0rem;color:{COLORS['text']};'>"
                f"{mic_svg} Voice Conversation</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Local Whisper STT + offline TTS. Microphone only activates when you click record; "
                "questions are not auto-saved as memories."
            )
        with top_r:
            st.button(
                "Return to Text Chat",
                key="voice_return_text_btn",
                icon=":material/chat:",
                width="stretch",
                on_click=_switch_to_text_chat,
            )

        # Genuine status badge reflecting actual state
        if st.session_state.voice_transcription_error:
            status_color = COLORS["danger"]
            status_text = "Transcription error — review message below"
        elif st.session_state.voice_draft_transcript.strip():
            dur = st.session_state.voice_last_duration
            dur_label = f" ({dur:.1f}s)" if dur is not None else ""
            status_color = COLORS["accent"]
            status_text = f"Transcript ready{dur_label} — edit or send below"
        else:
            status_color = COLORS["muted"]
            status_text = "Microphone standby — click Record to speak"

        tts_ready = is_tts_available() if config.VOICE_TTS_ENABLED else False
        tts_pill = (
            "Offline Voice Reply On"
            if tts_ready
            else ("Voice Reply Off" if not config.VOICE_TTS_ENABLED else "TTS Unavailable (Text Only)")
        )
        st.markdown(
            f"<div style='display:flex;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.5rem;'>"
            f"<span class='rm-model-pill'>"
            f"<span class='rm-status-dot' style='background:{status_color};'></span>"
            f"{html.escape(status_text)}</span>"
            f"<span class='rm-badge rm-badge-src'>{html.escape(tts_pill)}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Browser-native explicit Start/Stop microphone recorder (16 kHz PCM WAV)
        nonce = int(st.session_state.voice_recorder_nonce)
        recorded_audio = st.audio_input(
            "Start / Stop Voice Recording",
            sample_rate=16000,
            key=f"voice_audio_input_{nonce}",
            help="Grant browser microphone permission when prompted. Recording stops when you click Stop.",
        )

        if recorded_audio is not None:
            raw_bytes = recorded_audio.getvalue()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest != st.session_state.voice_last_digest:
                st.session_state.voice_last_digest = digest
                st.session_state.voice_transcription_error = None
                st.session_state.voice_saved_notice = None
                filename = getattr(recorded_audio, "name", None) or "voice_question.wav"
                try:
                    with st.spinner("Transcribing locally with Whisper..."):
                        st.caption("Transcription status: Processing audio locally...")
                        tx_result = transcribe_voice_recording(
                            filename=filename,
                            file_bytes=raw_bytes,
                        )
                    st.session_state.voice_draft_transcript = tx_result["transcript"]
                    st.session_state.voice_last_duration = tx_result["duration_seconds"]
                    st.session_state.voice_pending_audio_bytes = raw_bytes
                    st.session_state.voice_pending_filename = filename
                except Exception as exc:
                    st.session_state.voice_draft_transcript = ""
                    st.session_state.voice_last_duration = None
                    st.session_state.voice_pending_audio_bytes = None
                    st.session_state.voice_transcription_error = (
                        f"{exc} (Check microphone permissions or try speaking again.)"
                    )

        if st.session_state.voice_transcription_error:
            st.error(st.session_state.voice_transcription_error)

        if st.session_state.voice_saved_notice:
            st.success(st.session_state.voice_saved_notice)

        edited_transcript = st.text_area(
            "Editable Transcript",
            key="voice_draft_transcript",
            height=92,
            placeholder=(
                "Click Record above to speak your question, or edit your transcribed text here before submitting..."
            ),
        )

        with st.container(horizontal=True, gap="small"):
            send_clicked = st.button(
                "Submit Voice Question",
                key="voice_submit_btn",
                type="primary",
                icon=":material/send:",
                disabled=not key_ready,
            )
            st.button(
                "Clear Recording",
                key="voice_discard_btn",
                icon=":material/close:",
                on_click=_reset_transient_recording,
            )
            if st.session_state.get("voice_pending_audio_bytes") and edited_transcript.strip():
                if st.button(
                    "Save as Audio Memory",
                    key="voice_save_memory_btn",
                    icon=":material/bookmark_add:",
                    help="Explicitly store this recording as a permanent memory",
                ):
                    try:
                        saved_mem = save_audio_memory(
                            filename=str(st.session_state.voice_pending_filename),
                            file_bytes=bytes(st.session_state.voice_pending_audio_bytes),
                            title=f"Voice Note: {edited_transcript[:48].strip()}",
                            transcript=edited_transcript.strip(),
                            category=suggest_category(edited_transcript.strip(), ""),
                        )
                        st.session_state.voice_saved_notice = (
                            f"Saved voice recording as Memory #{saved_mem.id} ({saved_mem.category})."
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not save audio memory: {exc}")

    # Submit transcript cleanly into contextual RAG pipeline
    if send_clicked:
        cleaned_q = " ".join(edited_transcript.split())
        if not cleaned_q:
            st.warning("Record a voice question or enter text in the transcript box first.")
        else:
            with st.spinner("Searching memories and preparing response..."):
                turn_res = submit_voice_question(
                    transcript=cleaned_q,
                    conversation_id=active_conv_id,
                    top_k=int(st.session_state.rag_top_k),
                    min_score=int(st.session_state.rag_min_score) / 100.0,
                    synthesize_tts=bool(config.VOICE_TTS_ENABLED and tts_ready),
                )
            rag_resp = turn_res["rag_response"]
            if rag_resp.error:
                st.error(rag_resp.error)
            elif rag_resp.chat_id is not None:
                st.session_state.active_conversation_id = rag_resp.conversation_id
                st.session_state.chat_sources[rag_resp.chat_id] = rag_resp.sources
                st.session_state.setdefault("chat_evidence", {})[rag_resp.chat_id] = rag_resp.evidence
                st.session_state.setdefault("chat_chains", {})[rag_resp.chat_id] = rag_resp.reasoning_chains
                st.session_state.setdefault("chat_followups", {})[rag_resp.chat_id] = rag_resp.followup_suggestions
                st.session_state.setdefault("chat_related_previews", {})[rag_resp.chat_id] = rag_resp.related_previews
                if rag_resp.was_rewritten and rag_resp.rewritten_question:
                    st.session_state.chat_rewrites[rag_resp.chat_id] = (
                        rag_resp.rewritten_question
                    )
                if turn_res["tts_audio"] is not None:
                    st.session_state.voice_tts_audio_cache[rag_resp.chat_id] = turn_res[
                        "tts_audio"
                    ]
                    st.session_state.voice_playing_chat_id = rag_resp.chat_id
                    st.session_state.voice_tts_error = None
                elif turn_res["tts_error"]:
                    st.session_state.voice_tts_error = (
                        f"Voice playback unavailable: {turn_res['tts_error']}"
                    )
                    st.session_state.voice_playing_chat_id = None
                st.session_state.voice_reset_pending = True
                st.rerun()

    if st.session_state.voice_tts_error:
        st.warning(st.session_state.voice_tts_error)

    # Active conversation history (continuous voice + text follow-ups)
    active_conv_id = st.session_state.get("active_conversation_id")
    visible_history = (
        list_chat_history(limit=50, conversation_id=active_conv_id)
        if active_conv_id is not None
        else []
    )
    if not visible_history:
        return

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    for msg in visible_history:
        with st.chat_message("user", avatar=":material/mic:"):
            st.markdown(msg.question)
        with st.chat_message("assistant", avatar=":material/psychology:"):
            rewritten_q = st.session_state.chat_rewrites.get(msg.id)
            if rewritten_q:
                st.caption(f"Searched as: {rewritten_q}")
            st.markdown(msg.answer)

            if config.VOICE_TTS_ENABLED:
                is_playing = st.session_state.get("voice_playing_chat_id") == msg.id
                with st.container(horizontal=True, gap="small"):
                    st.button(
                        "Play Response",
                        key=f"voice_play_{msg.id}",
                        icon=":material/volume_up:",
                        on_click=_play_tts_for_message,
                        args=(msg.id, msg.answer),
                    )
                    if is_playing:
                        st.button(
                            "Stop Audio",
                            key=f"voice_stop_{msg.id}",
                            icon=":material/stop_circle:",
                            on_click=_stop_tts_playback,
                        )
                if is_playing and msg.id in st.session_state.voice_tts_audio_cache:
                    st.audio(
                        st.session_state.voice_tts_audio_cache[msg.id],
                        format="audio/wav",
                        autoplay=True,
                    )

            sources = st.session_state.chat_sources.get(msg.id, [])
            try:
                render_sources_fn(sources, chat_id=msg.id)
            except TypeError:
                render_sources_fn(sources)
