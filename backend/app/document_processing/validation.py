"""Upload validation. Never trust the filename: check extension, size AND file content."""
from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import PurePath

from app.core.errors import ValidationFailure

# The first bytes of a real file of each type ("magic numbers").
_MAGIC = {"pdf": b"%PDF-", "docx": b"PK\x03\x04", "xlsx": b"PK\x03\x04"}
# A DOCX/XLSX is a ZIP archive that must contain this internal file.
_ZIP_MARKER = {"docx": "word/document.xml", "xlsx": "xl/workbook.xml"}
_MAX_UNCOMPRESSED = 300 * 1024 * 1024  # protects against "zip bombs"


@dataclass(frozen=True)
class ValidatedFile:
    filename: str
    extension: str
    size_bytes: int
    sha256: str


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_upload(filename: str, data: bytes, allowed: tuple[str, ...], max_bytes: int) -> ValidatedFile:
    name = (filename or "").strip()
    if not name or name != PurePath(name).name or "\\" in name or name.startswith("."):
        raise ValidationFailure("Invalid filename.")
    ext = PurePath(name).suffix.lower().lstrip(".")
    if ext not in allowed:
        raise ValidationFailure(f"File type '.{ext}' is not allowed. Allowed types: {', '.join(allowed)}.")
    if not data:
        raise ValidationFailure("The file is empty.")
    if len(data) > max_bytes:
        raise ValidationFailure(f"The file is larger than the {max_bytes // (1024 * 1024)} MB limit.")

    magic = _MAGIC.get(ext)
    if magic and not data.startswith(magic):
        raise ValidationFailure(f"The file content does not look like a real .{ext} file.")
    if ext in _ZIP_MARKER:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if _ZIP_MARKER[ext] not in zf.namelist():
                    raise ValidationFailure(f"The file is not a valid .{ext} document.")
                if sum(i.file_size for i in zf.infolist()) > _MAX_UNCOMPRESSED:
                    raise ValidationFailure("The file expands to an unsafe size.")
        except zipfile.BadZipFile as exc:
            raise ValidationFailure(f"The file is corrupted or not a valid .{ext} document.") from exc
    if ext in {"txt", "csv"} and b"\x00" in data[:8192]:
        raise ValidationFailure("Binary data found in a text file.")
    return ValidatedFile(name, ext, len(data), sha256_hex(data))
