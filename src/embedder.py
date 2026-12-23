"""Interface to compute embeddings with Gemini Embedding 2.

Computes embeddings for a list of texts, respecting quota limits (~100 RPM,
30K TPM, 1,000 RPD) and caching each text vector on disk to avoid recomputation.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.cache import DiskCache, cache
from src.config import SETTINGS

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH_SIZE = 20
MIN_REQUEST_INTERVAL_S = 0.65
MAX_RETRIES = 4
INITIAL_BACKOFF_S = 2.0


def _normalize_model_name(model_name: str) -> str:
    return model_name.removeprefix("models/").strip()


def resolve_api_key(api_key: str | None = None, *, load_env: bool | None = None) -> str:
    """Resolve GOOGLE_API_KEY from argument, environment, or .env (outside pytest)."""
    if api_key and api_key.strip():
        return api_key.strip()

    should_load_env = (
        "PYTEST_CURRENT_TEST" not in os.environ if load_env is None else load_env
    )
    if should_load_env:
        load_dotenv(dotenv_path=REPO_ROOT / ".env", override=False)

    env_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not env_key:
        raise RuntimeError(
            "Embedder not configured. Provide GOOGLE_API_KEY in .env or environment."
        )
    return env_key


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = (
        "429",
        "resource_exhausted",
        "quota",
        "rate limit",
        "too many requests",
        "503",
        "unavailable",
        "deadline",
        "timeout",
    )
    return any(m in msg for m in markers)


class CachedGeminiEmbeddings(Embeddings):
    """LangChain Embeddings adapter with per-text disk cache, batching, and rate limiting."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        cache_store: DiskCache | None = None,
        api_key: str | None = None,
        load_env: bool | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        min_interval_s: float = MIN_REQUEST_INTERVAL_S,
        max_retries: int = MAX_RETRIES,
        batch_embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.model_name = _normalize_model_name(model_name or SETTINGS.models.embedder)
        self.cache_store = cache_store if cache_store is not None else cache
        self._api_key = api_key
        self._load_env = load_env
        self.batch_size = max(1, batch_size)
        self.min_interval_s = max(0.0, min_interval_s)
        self.max_retries = max(0, max_retries)
        self._batch_embed_fn = batch_embed_fn
        self._client: GoogleGenerativeAIEmbeddings | None = None
        self._last_request_ts: float = 0.0
        self.api_calls: int = 0

    def ensure_configured(self) -> None:
        """Raise RuntimeError if neither a custom backend nor GOOGLE_API_KEY is available."""
        if self._batch_embed_fn is None:
            resolve_api_key(self._api_key, load_env=self._load_env)

    def _get_client(self) -> GoogleGenerativeAIEmbeddings:
        if self._client is None:
            key = resolve_api_key(self._api_key, load_env=self._load_env)
            self._client = GoogleGenerativeAIEmbeddings(
                model=self.model_name,
                google_api_key=key,
            )
        return self._client

    def _respect_rate_limit(self) -> None:
        if self.min_interval_s <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0 and elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)

    def _embed_batch_with_retry(self, batch: list[str]) -> list[list[float]]:
        backoff = INITIAL_BACKOFF_S
        for attempt in range(self.max_retries + 1):
            self._respect_rate_limit()
            try:
                self._last_request_ts = time.monotonic()
                self.api_calls += 1
                if self._batch_embed_fn is not None:
                    return self._batch_embed_fn(batch)
                client = self._get_client()
                return client.embed_documents(batch, batch_size=len(batch))
            except Exception as exc:
                if attempt < self.max_retries and _is_retryable_error(exc):
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise RuntimeError(f"Gemini embedding request failed: {exc}") from exc
        raise RuntimeError("Gemini embedding request exhausted retries.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts using per-item disk cache and batched API calls."""
        if not texts:
            self.ensure_configured()
            return []

        results: dict[str, list[float]] = {}
        missing: list[str] = []
        seen_missing: set[str] = set()

        for text in texts:
            cached = self.cache_store.get(self.model_name, text)
            if cached is not None:
                results[text] = json.loads(cached)
            elif text not in seen_missing:
                seen_missing.add(text)
                missing.append(text)

        if missing:
            self.ensure_configured()
            for start in range(0, len(missing), self.batch_size):
                batch = missing[start : start + self.batch_size]
                vectors = self._embed_batch_with_retry(batch)
                for text, vec in zip(batch, vectors, strict=True):
                    float_vec = [float(v) for v in vec]
                    results[text] = float_vec
                    self.cache_store.set(self.model_name, text, json.dumps(float_vec))

        return [results[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_documents([text])[0]


_default_embedder = CachedGeminiEmbeddings()


def embed_texts(
    texts: list[str],
    *,
    cache_store: DiskCache | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
    load_env: bool | None = None,
) -> list[list[float]]:
    """Compute embeddings for a list of texts."""
    if (
        cache_store is None
        and model_name is None
        and api_key is None
        and load_env is None
    ):
        return _default_embedder.embed_documents(texts)

    embedder = CachedGeminiEmbeddings(
        model_name=model_name,
        cache_store=cache_store,
        api_key=api_key,
        load_env=load_env,
    )
    return embedder.embed_documents(texts)
