"""Simple helpers for file, folder, and hash operations.

Lightweight utilities reused across modules.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    """Create the folder (and parents) if missing, return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_text(path: str | Path) -> str:
    """Read text content from a file."""
    return Path(path).read_text(encoding="utf-8")


def write_text(path: str | Path, content: str) -> None:
    """Write text content to a file, creating parent folders if needed."""
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(content, encoding="utf-8")


def read_json(path: str | Path) -> dict:
    """Read a JSON file and return the dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data: dict) -> None:
    """Write a dictionary as indented JSON."""
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def sha256(text: str) -> str:
    """Return SHA-256 hash of a string, used as cache key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
