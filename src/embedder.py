"""Interface to compute embeddings with Gemini Embedding 2.

Computes embeddings for a list of texts, respecting quota limits and
caching results on disk to avoid recomputation.
"""

from __future__ import annotations

from src.cache import cache


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Compute embeddings for a list of texts.

    Args:
        texts: list of strings to embed.

    Returns:
        List of vectors (one per text), each as a list of floats.
    """
    model_name = "gemini-embedder"
    identifier = "||".join(texts)
    cached = cache.get(model_name, identifier)
    if cached is not None:
        import json
        return json.loads(cached)

    raise RuntimeError("Embedder not configured. Provide GOOGLE_API_KEY and implement the Gemini Embedding call.")
