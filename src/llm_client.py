"""Interface to call the LLM (Gemini).

Single entry point other modules use to query the model, with caching
to avoid duplicate calls within quota limits.
"""

from __future__ import annotations

from src.cache import cache


def call_llm(prompt: str, system: str | None = None) -> str:
    """Send a prompt to the LLM and return the response string.

    Args:
        prompt: text to send to the model.
        system: optional system instruction (e.g., model role).

    Returns:
        The model-generated response.
    """
    model_name = "gemini-llm"
    identifier = f"{system or ''}::{prompt}"
    cached = cache.get(model_name, identifier)
    if cached is not None:
        return cached

    raise RuntimeError("LLM client not configured. Provide GOOGLE_API_KEY and implement the Gemini call.")
