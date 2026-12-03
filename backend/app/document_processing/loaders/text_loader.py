"""Plain text loader with encoding detection."""
from __future__ import annotations

import re

from app.core.errors import ProcessingError
from app.document_processing.loaders.common import paginate
from app.document_processing.models import ExtractedDocument


def _decode(data: bytes) -> tuple[str, str]:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1"), "latin-1"  # latin-1 accepts every byte value


def load_txt(data: bytes) -> ExtractedDocument:
    text, encoding = _decode(data)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if b.strip()]
    if not blocks:
        raise ProcessingError("The text file contains no text.")
    return ExtractedDocument(pages=paginate(blocks), metadata={"encoding": encoding},
                             warnings=["Text files have no pages: pages are logical groupings."])
