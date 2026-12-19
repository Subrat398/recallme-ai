"""Automated tests for RecallMe AI Phase 4 (Voice, Image OCR, PDF, Security & RAG)."""

from __future__ import annotations

import io
from pathlib import Path
import struct
from types import SimpleNamespace
import wave
import pytest
from PIL import Image, ImageDraw, ImageFont

from database.db import init_db
from services.audio_service import save_audio_memory, transcribe_audio_bytes
from services.document_service import extract_text_from_pdf_bytes, save_pdf_memory
from services.embedding_service import get_chroma_collection, get_indexed_memory_ids
from services.memory_service import get_memory_stats, search_memories_semantic
from services.ocr_service import extract_text_from_image_bytes, save_image_memory
from services.rag_service import ask_recallme


def _make_valid_wav_bytes(duration_frames: int = 800) -> bytes:
    """Create minimal valid PCM WAV bytes in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * duration_frames)
    return buf.getvalue()


def _make_text_png_bytes(text_lines: list[str]) -> bytes:
    """Render crisp dark text onto a white PNG image for real Tesseract OCR testing."""
    img = Image.new("RGB", (900, 260), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=32) if hasattr(ImageFont, "load_default") else None
    y = 35
    for line in text_lines:
        if font is not None:
            draw.text((30, y), line, fill=(0, 0, 0), font=font)
        else:
            draw.text((30, y), line, fill=(0, 0, 0))
        y += 65

    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    """Construct a valid multi-page PDF byte stream without external PDF writers."""
    objects: list[bytes] = []

    # Object 1: Catalog, Object 2: Pages (placeholder updated after pages built)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(b"")  # placeholder for 2 0 obj

    page_obj_nums: list[int] = []
    font_obj_num = 3 + len(page_texts) * 2

    for idx, text in enumerate(page_texts):
        page_num = 3 + idx * 2
        content_num = page_num + 1
        page_obj_nums.append(page_num)

        page_dict = (
            f"{page_num} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_num} 0 R >> >> "
            f"/Contents {content_num} 0 R >>\nendobj\n"
        ).encode("ascii")
        objects.append(page_dict)

        escaped = (
            text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        )
        stream_data = (
            f"BT\n/F1 14 Tf\n72 720 Td\n({escaped}) Tj\nET\n"
            if text
            else ""
        ).encode("latin-1")
        content_obj = (
            f"{content_num} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream\nendobj\n"
        )
        objects.append(content_obj)

    kids_refs = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects[1] = (
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_refs}] /Count {len(page_obj_nums)} >>\nendobj\n"
    ).encode("ascii")

    font_obj = (
        f"{font_obj_num} 0 obj\n"
        f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    ).encode("ascii")
    objects.append(font_obj)

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


class _FakeWhisperModel:
    """Mocked Whisper model verifying temp file existence during transcription."""

    def __init__(self, text: str) -> None:
        self._text = text
        self.called_paths: list[str] = []

    def transcribe(self, audio_path: str) -> dict[str, str]:
        assert Path(audio_path).exists()
        self.called_paths.append(audio_path)
        return {"text": self._text, "language": "en"}


class _FakeGeminiClient:
    """Mocked Gemini client for Phase 4 multimodal RAG tests."""

    def __init__(self, reply_text: str) -> None:
        self.calls: list[dict[str, object]] = []
        self._reply_text = reply_text
        self.models = self

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(text=self._reply_text)


@pytest.fixture()
def isolated_env(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Provide isolated SQLite DB, ChromaDB, and uploads directories."""
    db_file = tmp_path / "phase4_test.db"
    chroma_dir = tmp_path / "phase4_chroma"
    uploads_dir = tmp_path / "phase4_uploads"
    init_db(db_file)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return db_file, chroma_dir, uploads_dir


def test_audio_transcription_save_search_and_rag(
    isolated_env: tuple[Path, Path, Path],
) -> None:
    """Test mocked Whisper transcription, temp cleanup, SQLite + ChromaDB, and RAG."""
    db_file, chroma_dir, uploads_dir = isolated_env
    wav_bytes = _make_valid_wav_bytes()
    fake_whisper = _FakeWhisperModel(
        "Reminder: Meet Prof. Mehta on Friday at 3 PM to discuss the AI capstone."
    )

    transcribed = transcribe_audio_bytes(
        filename="../../unsafe_path/voice_note.wav",
        file_bytes=wav_bytes,
        whisper_model=fake_whisper,
    )
    assert "Prof. Mehta" in transcribed["transcript"]
    # Temporary file used by Whisper must be cleaned up immediately
    assert len(fake_whisper.called_paths) == 1
    assert not Path(fake_whisper.called_paths[0]).exists()

    saved = save_audio_memory(
        filename="../../unsafe_path/voice_note.wav",
        file_bytes=wav_bytes,
        title=transcribed["suggested_title"],
        transcript=transcribed["transcript"],
        category="Education",
        person="Prof. Mehta",
        tags="meeting, capstone",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )

    assert saved.source_type == "audio"
    assert "Prof. Mehta" in saved.extracted_text
    assert saved.id in get_indexed_memory_ids(chroma_dir=chroma_dir)
    # File saved safely inside uploads_dir/audio without traversal
    audio_files = list((uploads_dir / "audio").glob("*.wav"))
    assert len(audio_files) == 1
    assert audio_files[0].resolve().is_relative_to(uploads_dir.resolve())

    # Semantic search & RAG retrieval
    hits = search_memories_semantic(
        query="When am I meeting Prof. Mehta?",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(hits) == 1
    assert hits[0]["memory"].id == saved.id

    fake_gemini = _FakeGeminiClient(
        "You have a meeting with Prof. Mehta on Friday at 3 PM about the AI capstone."
    )
    rag_resp = ask_recallme(
        question="When am I meeting Prof. Mehta?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=fake_gemini,
    )
    assert rag_resp.found is True
    assert "Friday at 3 PM" in rag_resp.answer
    assert rag_resp.sources[0].title == saved.title


def test_image_ocr_extraction_save_and_rag(
    isolated_env: tuple[Path, Path, Path],
) -> None:
    """Test real Tesseract OCR on a generated PNG, SQLite/Chroma storage, and RAG."""
    db_file, chroma_dir, uploads_dir = isolated_env
    png_bytes = _make_text_png_bytes(
        ["Book to buy:", "Designing Data-Intensive Applications"]
    )

    ocr_result = extract_text_from_image_bytes("book_note.png", png_bytes)
    assert ocr_result["has_text"] is True
    assert "Designing" in ocr_result["extracted_text"]

    saved = save_image_memory(
        filename="book_note.png",
        file_bytes=png_bytes,
        title="Book Shopping Screenshot",
        extracted_text=ocr_result["extracted_text"],
        category="Shopping",
        tags="book, reading",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )
    assert saved.source_type == "image"
    assert len(list((uploads_dir / "images").glob("*.png"))) == 1
    assert saved.id in get_indexed_memory_ids(chroma_dir=chroma_dir)

    hits = search_memories_semantic(
        query="Which book screenshot did I save?",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert hits[0]["memory"].id == saved.id

    fake_gemini = _FakeGeminiClient(
        "Your saved screenshot mentions Designing Data-Intensive Applications."
    )
    rag_resp = ask_recallme(
        question="Which book did I save in my image note?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=fake_gemini,
    )
    assert rag_resp.found is True
    assert rag_resp.sources[0].title == "Book Shopping Screenshot"


def test_pdf_multipage_scanned_and_rag(
    isolated_env: tuple[Path, Path, Path],
) -> None:
    """Test multi-page PDF extraction, chunked indexing, scanned PDF warning, and RAG."""
    db_file, chroma_dir, uploads_dir = isolated_env

    # Multi-page long PDF (forces > 1 ChromaDB chunk)
    page1 = "SQL Study Plan: Practice Window Functions and CTE queries every morning. " * 6
    page2 = "Deadline reminder: Submit the database project report by December 20."
    pdf_bytes = _build_pdf_bytes([page1, page2])

    extracted = extract_text_from_pdf_bytes("sql_plan.pdf", pdf_bytes)
    assert extracted["is_scanned"] is False
    assert extracted["page_count"] == 2
    assert extracted["pages_with_text"] == 2
    assert "December 20" in extracted["extracted_text"]

    saved = save_pdf_memory(
        filename="sql_plan.pdf",
        file_bytes=pdf_bytes,
        title="SQL Study Plan PDF",
        extracted_text=extracted["extracted_text"],
        page_count=extracted["page_count"],
        category="Education",
        tags="sql, project",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )
    assert saved.source_type == "pdf"
    assert len(list((uploads_dir / "pdfs").glob("*.pdf"))) == 1

    # Verify chunking produced multiple vector chunks linked to this memory
    collection = get_chroma_collection(chroma_dir)
    chunk_metas = collection.get(where={"memory_id": saved.id}, include=["metadatas"])["metadatas"]
    assert len(chunk_metas) >= 2

    hits = search_memories_semantic(
        query="What is the database project report deadline?",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert hits[0]["memory"].id == saved.id

    fake_gemini = _FakeGeminiClient(
        "The database project report deadline in your PDF is December 20."
    )
    rag_resp = ask_recallme(
        question="When is the database project report due?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=fake_gemini,
    )
    assert rag_resp.found is True
    assert "December 20" in rag_resp.answer
    assert rag_resp.sources[0].title == "SQL Study Plan PDF"

    # Scanned / empty-text PDF handling
    scanned_pdf = _build_pdf_bytes([""])
    scanned_res = extract_text_from_pdf_bytes("scanned.pdf", scanned_pdf)
    assert scanned_res["is_scanned"] is True
    assert "OCR may be required" in scanned_res["warning"]
    with pytest.raises(ValueError, match="OCR may be required"):
        save_pdf_memory(
            filename="scanned.pdf",
            file_bytes=scanned_pdf,
            title="Scanned PDF",
            extracted_text=scanned_res["extracted_text"],
            db_path=db_file,
            chroma_dir=chroma_dir,
            uploads_dir=uploads_dir,
        )

    stats = get_memory_stats(db_path=db_file)
    assert stats["by_source"]["pdf"] == 1


def test_upload_validation_security_and_corrupt_files(
    isolated_env: tuple[Path, Path, Path],
) -> None:
    """Verify extension, empty file, corrupt header, and max-size validation."""
    db_file, chroma_dir, uploads_dir = isolated_env

    # Empty files rejected
    with pytest.raises(ValueError, match="empty"):
        transcribe_audio_bytes("note.wav", b"")
    with pytest.raises(ValueError, match="empty"):
        extract_text_from_image_bytes("img.png", b"")
    with pytest.raises(ValueError, match="empty"):
        extract_text_from_pdf_bytes("doc.pdf", b"")

    # Wrong extension rejected
    with pytest.raises(ValueError, match="Unsupported file type"):
        transcribe_audio_bytes("script.exe", b"MZ123456")
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_image_bytes("notes.gif", b"GIF89a")
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_pdf_bytes("notes.txt", b"hello")

    # Spoofed/corrupted bytes with valid extensions rejected
    with pytest.raises(ValueError, match="Invalid or corrupted WAV"):
        transcribe_audio_bytes("fake.wav", b"not actually wav bytes" * 5)
    with pytest.raises(ValueError, match="Invalid or corrupted image"):
        extract_text_from_image_bytes("fake.png", b"not actually png bytes")
    with pytest.raises(ValueError, match="Invalid or corrupted PDF"):
        extract_text_from_pdf_bytes("fake.pdf", b"not actually pdf bytes")

    # File size enforcement (1 MB limit exceeded by ~1.2 MB payload)
    oversized_wav = _make_valid_wav_bytes(duration_frames=700_000)
    with pytest.raises(ValueError, match="exceeds the 1 MB limit"):
        transcribe_audio_bytes("big.wav", oversized_wav, max_size_mb=1)

    # Confirm no files were written to uploads_dir on failed validations
    assert list(uploads_dir.rglob("*")) == []


def test_multimodal_add_memory_tabs_in_streamlit_apptest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the updated Add Memory page with 4 tabs renders cleanly in Streamlit AppTest."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module

    test_db = tmp_path / "ui_p4.db"
    test_chroma = tmp_path / "ui_p4_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Add Memory").run()
    assert not at.exception
    assert len(at.tabs) == 4
