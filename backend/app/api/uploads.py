"""Read an uploaded file without letting a huge upload fill the server's memory."""
from __future__ import annotations

from typing import Protocol

from app.core.errors import ValidationFailure


class AsyncReadable(Protocol):
    async def read(self, size: int = -1) -> bytes: ...


async def read_limited(file: AsyncReadable, max_bytes: int, chunk_size: int = 1024 * 1024) -> bytes:
    """Read in chunks and stop as soon as the limit is exceeded (we never hold more than max_bytes + one chunk)."""
    buffer = bytearray()
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            return bytes(buffer)
        buffer += chunk
        if len(buffer) > max_bytes:
            raise ValidationFailure(f"File is too large. The limit is {max_bytes // (1024 * 1024)} MB.")
