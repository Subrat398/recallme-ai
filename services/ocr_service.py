"""Image OCR extraction and image memory service using Tesseract OCR."""

from __future__ import annotations

import io
from pathlib import Path
import shutil
from typing import Any, Callable

from PIL import Image, UnidentifiedImageError
import pytesseract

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


def _configure_tesseract() -> None:
    """Locate the Tesseract OCR binary on macOS if not already configured."""
    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
        return
    if shutil.which("tesseract"):
        return
    for candidate in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"):
        if Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return


def validate_image_bytes(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int | None = None,
) -> str:
    """Validate image extension, file size, and actual PNG/JPEG image integrity."""
    ext = validate_upload(
        filename=filename,
        file_bytes=file_bytes,
        allowed_extensions=config.ALLOWED_IMAGE_EXTENSIONS,
        max_size_mb=max_size_mb,
    )

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img_format = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    if img_format not in {"PNG", "JPEG"}:
        raise ValueError(
            f"Unsupported image format '{img_format or 'unknown'}'. Upload PNG, JPG, or JPEG."
        )

    return ext


def extract_text_from_image_bytes(
    filename: str,
    file_bytes: bytes,
    ocr_func: Callable[[Image.Image], str] | None = None,
    max_size_mb: int | None = None,
) -> dict[str, Any]:
    """Run Tesseract OCR on an uploaded image without performing person recognition."""
    validate_image_bytes(filename, file_bytes, max_size_mb=max_size_mb)
    _configure_tesseract()

    try:
        with Image.open(io.BytesIO(file_bytes)) as raw_img:
            rgb_img = raw_img.convert("RGB")
            width, height = rgb_img.size
            if ocr_func is not None:
                raw_text = ocr_func(rgb_img)
            else:
                raw_text = pytesseract.image_to_string(rgb_img)
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"OCR extraction failed: {exc}") from exc

    extracted = clean_whitespace(raw_text)
    has_text = bool(extracted)

    return {
        "extracted_text": extracted,
        "has_text": has_text,
        "dimensions": (width, height),
        "suggested_title": suggest_title_from_text(extracted, fallback_filename=filename),
        "suggested_summary": generate_fallback_summary(extracted) if has_text else "",
        "suggested_category": suggest_category(extracted, filename),
    }


def save_image_memory(
    filename: str,
    file_bytes: bytes,
    title: str,
    extracted_text: str,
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
    """Persist the uploaded image, OCR text, SQLite record, and ChromaDB index."""
    validate_image_bytes(filename, file_bytes, max_size_mb=max_size_mb)

    cleaned_text = clean_whitespace(extracted_text)
    if not cleaned_text:
        raise ValueError(
            "Extracted image text cannot be empty. Run OCR or type notes from the image before saving."
        )

    saved_path = save_upload_bytes(
        filename=filename,
        file_bytes=file_bytes,
        subdir="images",
        uploads_dir=uploads_dir,
    )
    rel_path = format_relative_storage_path(saved_path)
    original_record = f"Image file: {rel_path}"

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
            source_type="image",
            db_path=db_path,
            chroma_dir=chroma_dir,
        )
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise
