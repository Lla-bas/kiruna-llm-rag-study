"""Disk cache for LLM responses and embeddings already computed.

Avoids duplicate calls to stay within quota limits (LLM ~15 req/min,
500/day; embedder ~100 req/min, 1,000/day) and shares work across team members.

Each entry is a JSON file in <cache_dir>/<key>.json, keyed by SHA-256 of
(model_name + identifier).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from src.utils import ensure_dir, read_json, write_json


def _cache_key(model_name: str, identifier: str) -> str:
    """Build cache key from model name and identifier."""
    raw = f"{model_name}:{identifier}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class DiskCache:
    """Simple disk cache: each entry is a JSON file."""

    def __init__(self, cache_dir: str = ".cache") -> None:
        self.cache_dir = ensure_dir(cache_dir)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, model_name: str, identifier: str) -> str | None:
        """Return cached value, or None if not present."""
        key = _cache_key(model_name, identifier)
        path = self._path(key)
        if not path.exists():
            return None
        data = read_json(path)
        return data.get("value")

    def set(self, model_name: str, identifier: str, value: str) -> None:
        """Save a value in cache, associated with model and identifier."""
        key = _cache_key(model_name, identifier)
        path = self._path(key)
        data = {
            "model": model_name,
            "identifier": identifier,
            "value": value,
            "saved_at": time.time(),
        }
        write_json(path, data)

    def contains(self, model_name: str, identifier: str) -> bool:
        """Check if a key is already in cache."""
        return self.get(model_name, identifier) is not None


cache = DiskCache()
