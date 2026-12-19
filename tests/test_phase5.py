"""Automated tests for RecallMe AI Phase 5 (Dashboard, Daily Summary, E2E Polish & QA)."""

from __future__ import annotations

from datetime import date, timedelta
import io
from pathlib import Path
from types import SimpleNamespace
import wave
import pytest
from PIL import Image, ImageDraw

from database.db import get_connection, init_db
from services.audio_service import save_audio_memory
from services.document_service import save_pdf_memory
from services.embedding_service import get_indexed_memory_ids, semantic_search
from services.memory_service import (
    create_memory,
    delete_memory,
    generate_daily_summary,
    get_memory_activity,
    get_memory_by_id,
    get_memory_stats,
    sync_sqlite_to_vector_store,
    update_memory,
)
from services.ocr_service import save_image_memory


def _make_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 400)
    return buf.getvalue()


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (200, 80), color=(255, 255, 255))
    ImageDraw.Draw(img).text((10, 20), "Receipt", fill=(0, 0, 0))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _make_simple_pdf_bytes() -> bytes:
    stream = b"BT\n/F1 12 Tf\n72 720 Td\n(Phase 5 PDF) Tj\nET\n"
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = io.BytesIO(b"%PDF-1.4\n")
    buf.seek(0, io.SEEK_END)
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


@pytest.fixture()
def isolated_env(tmp_path: Path) -> tuple[Path, Path, Path]:
    db_file = tmp_path / "phase5_test.db"
    chroma_dir = tmp_path / "phase5_chroma"
    uploads_dir = tmp_path / "phase5_uploads"
    init_db(db_file)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return db_file, chroma_dir, uploads_dir


def test_daily_summary_grouping_and_empty_dates(
    isolated_env: tuple[Path, Path, Path],
) -> None:
    """Verify deterministic local Daily Summary accuracy and empty-day handling."""
    db_file, chroma_dir, _ = isolated_env

    # Empty database check
    empty_summary = generate_daily_summary(db_path=db_file)
    assert empty_summary["total"] == 0
    assert "No memories were saved" in str(empty_summary["headline"])

    # Add memories today across categories
    create_memory(
        title="SQL Practice",
        original_content="Review window functions and CTEs.",
        category="Education",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    create_memory(
        title="Buy Coffee Beans",
        original_content="Order Ethiopian coffee beans.",
        category="Shopping",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    create_memory(
        title="Python Course",
        original_content="Finish async module.",
        category="Education",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    today_summary = generate_daily_summary(db_path=db_file)
    assert today_summary["total"] == 3
    assert "3 memories" in str(today_summary["headline"])
    assert "2 Education" in str(today_summary["headline"])
    assert "1 Shopping" in str(today_summary["headline"])
    assert set(today_summary["grouped_by_category"].keys()) == {"Education", "Shopping"}

    # Future date with no entries
    tomorrow = date.today() + timedelta(days=1)
    tomorrow_summary = generate_daily_summary(start_date=tomorrow, db_path=db_file)
    assert tomorrow_summary["total"] == 0
    assert "No memories were saved" in str(tomorrow_summary["headline"])


def test_edit_extracted_text_and_delete_cleans_uploads_for_multimodal(
    isolated_env: tuple[Path, Path, Path],
) -> None:
    """Editing extracted_text updates SQLite + ChromaDB; deleting removes upload files."""
    db_file, chroma_dir, uploads_dir = isolated_env

    audio_mem = save_audio_memory(
        filename="voice.wav",
        file_bytes=_make_wav_bytes(),
        title="Team Sync",
        transcript="Original meeting note about budgeting.",
        category="Career",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )
    image_mem = save_image_memory(
        filename="scan.png",
        file_bytes=_make_png_bytes(),
        title="Store Receipt",
        extracted_text="Purchased USB-C hub for 45 dollars.",
        category="Finance",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )
    pdf_mem = save_pdf_memory(
        filename="guide.pdf",
        file_bytes=_make_simple_pdf_bytes(),
        title="Travel Guide",
        extracted_text="Kyoto itinerary includes Fushimi Inari.",
        category="Travel",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )

    # Edit extracted_text on image memory and verify ChromaDB + SQLite stay aligned
    updated_img = update_memory(
        memory_id=image_mem.id,
        title="Updated Monitor Receipt",
        original_content=image_mem.original_content,
        category="Shopping",
        extracted_text="Purchased LG Ultrawide Monitor at Best Buy.",
        summary="",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert updated_img is not None
    assert "LG Ultrawide Monitor" in updated_img.extracted_text

    hits = semantic_search(
        query="LG Ultrawide Monitor",
        chroma_dir=chroma_dir,
    )
    assert hits and hits[0]["memory_id"] == image_mem.id

    # Verify stats & activity
    stats = get_memory_stats(db_path=db_file)
    assert stats["total_memories"] == 3
    assert stats["by_source"] == {"text": 0, "audio": 1, "image": 1, "pdf": 1}

    activity = get_memory_activity(days=7, db_path=db_file)
    assert len(activity) == 7
    assert activity[-1]["count"] == 3

    # Verify sync_sqlite_to_vector_store reports 0 newly_indexed when already synced
    sync_res = sync_sqlite_to_vector_store(db_path=db_file, chroma_dir=chroma_dir)
    assert sync_res == {"newly_indexed": 0, "chunks_added": 0, "already_indexed": 3}

    # Delete all three and verify SQLite, ChromaDB, and uploaded files are cleaned up
    for mem in (audio_mem, image_mem, pdf_mem):
        assert delete_memory(
            mem.id, db_path=db_file, chroma_dir=chroma_dir, uploads_dir=uploads_dir
        )
        assert get_memory_by_id(mem.id, db_path=db_file) is None

    assert get_indexed_memory_ids(chroma_dir=chroma_dir) == set()
    remaining_files = [p for p in uploads_dir.rglob("*") if p.is_file()]
    assert remaining_files == []


def test_ui_dashboard_edit_form_all_memories_and_daily_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Phase 1 edit form fix, Dashboard charts, All Memories filters, and Daily Summary UI."""
    from streamlit.testing.v1 import AppTest
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import utils.config as config_module

    test_db = tmp_path / "ui_p5.db"
    test_chroma = tmp_path / "ui_p5_chroma"
    init_db(test_db)

    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setattr(config_module, "CHROMA_DB_PATH", test_chroma)

    at = AppTest.from_file(
        str(Path(__file__).resolve().parent.parent / "app.py"),
        default_timeout=20,
    )
    at.run()
    assert not at.exception

    # Empty dashboard onboarding -> Add Memory
    at.sidebar.radio[0].set_value("Add Memory").run()
    at.text_input[0].set_value("Phase 5 Test Note")
    at.text_area[0].set_value("Remember to review Streamlit deployment checklist.")
    [b for b in at.button if "Save Memory" in b.label][0].click().run()
    assert not at.exception

    # Dashboard with populated metrics & charts
    at.sidebar.radio[0].set_value("Dashboard").run()
    assert not at.exception

    # All Memories inline Edit form (verifying Phase 1 edit-form fix)
    at.sidebar.radio[0].set_value("All Memories").run()
    [b for b in at.button if "Edit" in b.label][0].click().run()
    title_input = [t for t in at.text_input if t.key and "edit_title" in t.key][0]
    title_input.set_value("Updated Phase 5 Note")
    [b for b in at.button if "Save Changes" in b.label][0].click().run()
    assert not at.exception
    assert get_memory_by_id(1, db_path=test_db).title == "Updated Phase 5 Note"

    # Daily Summary page
    at.sidebar.radio[0].set_value("Daily Summary").run()
    assert not at.exception
    assert any("1 memory" in s.value for s in at.success)


def test_security_gitignore_protects_private_files() -> None:
    """Confirm .gitignore excludes secrets, local DBs, ChromaDB, and user uploads."""
    gitignore_text = (
        Path(__file__).resolve().parent.parent / ".gitignore"
    ).read_text(encoding="utf-8")

    for pattern in (".env", "data/*.db", "uploads/**", "chroma_db/**", "__pycache__/"):
        assert pattern in gitignore_text
