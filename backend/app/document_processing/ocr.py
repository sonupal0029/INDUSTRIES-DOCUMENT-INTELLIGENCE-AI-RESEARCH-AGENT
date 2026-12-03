"""OCR (optical character recognition) with Tesseract, used for scanned pages."""
from __future__ import annotations

from app.core.errors import OCRUnavailable


def ocr_image(image, language: str = "eng", tesseract_cmd: str | None = None) -> str:
    """Return the text found in a PIL image.

    Raises OCRUnavailable when pytesseract or the Tesseract program is missing, so the
    caller can record a warning instead of crashing the whole document.
    """
    try:
        import pytesseract
    except ImportError as exc:
        raise OCRUnavailable("pytesseract is not installed (pip install pytesseract).") from exc
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    try:
        return pytesseract.image_to_string(image, lang=language)
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailable("Tesseract is not installed or TESSERACT_CMD is not set.") from exc
    except pytesseract.TesseractError as exc:
        raise OCRUnavailable(f"Tesseract failed: {str(exc)[:200]}") from exc
