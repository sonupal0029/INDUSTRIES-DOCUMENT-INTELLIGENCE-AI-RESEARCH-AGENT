"""PostgreSQL cannot store the NUL character (\\x00) in text columns or JSON strings: the whole INSERT fails.
PDF extractors sometimes produce it. We strip it at the database boundary so one odd character can never make an upload fail."""
from __future__ import annotations

from typing import Any


def strip_nul(value: Any) -> Any:
    """Remove \\x00 from strings, also inside lists, tuples and dict keys/values. Other types pass through unchanged."""
    if isinstance(value, str):
        return value.replace("\x00", "") if "\x00" in value else value
    if isinstance(value, list):
        return [strip_nul(v) for v in value]
    if isinstance(value, tuple):
        return tuple(strip_nul(v) for v in value)
    if isinstance(value, dict):
        return {strip_nul(k): strip_nul(v) for k, v in value.items()}
    return value
