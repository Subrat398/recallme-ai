"""PDF text extraction and document memory service using PyPDF."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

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


def validate_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int | None = None,
) -> str:
    """Validate PDF extension, size, and PDF file header signature."""
    ext = validate_upload(
        filename=filename,
        file_bytes=file_bytes,
        allowed_extensions=config.ALLOWED_PDF_EXTENSIONS,
        max_size_mb=max_size_mb,
    )

    if b"%PDF-" not in file_bytes[:1024]:
        raise ValueError("Invalid or corrupted PDF file (missing PDF header).")

    return ext


def extract_text_from_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int | None = None,
) -> dict[str, Any]:
    """Extract text from all pages of a PDF and detect empty/scanned documents."""
    validate_pdf_bytes(filename, file_bytes, max_size_mb=max_size_mb)

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            raise ValueError(
                "This PDF is password-protected or encrypted and cannot be extracted."
            )

        page_count = len(reader.pages)
        if page_count == 0:
            raise ValueError("This PDF has 0 pages.")

        page_texts: list[str] = []
        pages_with_text = 0
        for idx, page in enumerate(reader.pages, start=1):
            raw_page_text = clean_whitespace(page.extract_text() or "")
            if raw_page_text:
                pages_with_text += 1
                page_texts.append(f"[Page {idx}]\n{raw_page_text}")
    except ValueError:
        raise
    except (PdfReadError, Exception) as exc:
        raise ValueError(f"Unable to read PDF file (it may be corrupted): {exc}") from exc

    combined_text = "\n\n".join(page_texts).strip()
    is_scanned = not bool(combined_text)

    if is_scanned:
        return {
            "extracted_text": "",
            "page_count": page_count,
            "pages_with_text": 0,
            "is_scanned": True,
            "warning": (
                "No selectable text was found in this PDF. It appears to be a scanned or "
                "image-only PDF, so OCR may be required before saving."
            ),
            "suggested_title": suggest_title_from_text("", fallback_filename=filename),
            "suggested_summary": "",
            "suggested_category": "Important Information",
        }

    return {
        "extracted_text": combined_text,
        "page_count": page_count,
        "pages_with_text": pages_with_text,
        "is_scanned": False,
        "warning": "",
        "suggested_title": suggest_title_from_text(combined_text, fallback_filename=filename),
        "suggested_summary": generate_fallback_summary(combined_text),
        "suggested_category": suggest_category(combined_text, filename),
    }


def save_pdf_memory(
    filename: str,
    file_bytes: bytes,
    title: str,
    extracted_text: str,
    page_count: int = 1,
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
    """Persist the uploaded PDF, extracted text, SQLite record, and chunked ChromaDB vectors."""
    validate_pdf_bytes(filename, file_bytes, max_size_mb=max_size_mb)

    cleaned_text = clean_whitespace(extracted_text)
    if not cleaned_text:
        raise ValueError(
            "PDF extracted text is empty. If this is a scanned PDF, OCR may be required "
            "or you must enter text manually before saving."
        )

    saved_path = save_upload_bytes(
        filename=filename,
        file_bytes=file_bytes,
        subdir="pdfs",
        uploads_dir=uploads_dir,
    )
    rel_path = format_relative_storage_path(saved_path)
    original_record = f"PDF file: {rel_path} ({max(1, int(page_count))} page(s))"

    try:
        return create_memory(
            title=title,
            original_content=original_record,
            extracted_text=cleaned_text,
            summary=summary,
            category=category,
            person=person,
            tags=tags,
            entities=entities,
            auto_enrich=auto_enrich,
            llm_client=llm_client,
            source_type="pdf",
            db_path=db_path,
            chroma_dir=chroma_dir,
        )
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise
