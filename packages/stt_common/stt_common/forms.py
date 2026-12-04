from __future__ import annotations

import json
from typing import Any


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def parse_float(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int_or_auto(value: Any, default: str | int = "auto") -> str | int:
    if value is None or value == "":
        return default
    s = str(value).strip().lower()
    if s == "auto":
        return "auto"
    try:
        return int(s)
    except ValueError:
        return default


def parse_list(value: Any) -> list[str]:
    """Accept JSON array, comma-separated string, or repeated form values."""
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    s = str(value).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            data = json.loads(s)
            if isinstance(data, list):
                return [str(x) for x in data]
        except json.JSONDecodeError:
            pass
    return [p.strip() for p in s.split(",") if p.strip()]
