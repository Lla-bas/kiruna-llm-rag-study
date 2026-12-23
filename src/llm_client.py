"""Interface to call the LLM (Gemini).

Single entry point other modules use to query the model, with caching
to avoid duplicate calls within quota limits.
"""

from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from src.cache import cache
from src.config import SETTINGS


# Carica le variabili da .env nel processo corrente (chiave mai scritta a mano nel codice).
load_dotenv()

_API_KEY = os.getenv("GOOGLE_API_KEY")

_client: "genai.Client | None" = None


def _get_client() -> genai.Client:
    """Restituisce il client Gemini, sollevando RuntimeError se manca la chiave API."""
    if not _API_KEY:
        raise RuntimeError(
            "LLM client not configured. Provide GOOGLE_API_KEY in .env and implement the Gemini call."
        )
    global _client
    if _client is None:
        _client = genai.Client(api_key=_API_KEY)
    return _client


# Ultima chiamata effettuata, per il rate limiting (~15 req/min => ~4s tra le chiamate).
_last_call_time: float | None = None
_MIN_INTERVAL = 60.0 / 15.0  # 4 secondi


def _wait_for_rate_limit() -> None:
    """Attende se necessario per rispettare circa 15 richieste al minuto."""
    global _last_call_time
    if _last_call_time is not None:
        elapsed = time.time() - _last_call_time
        if elapsed < _MIN_INTERVAL:
            time.sleep(_MIN_INTERVAL - elapsed)


def call_llm(prompt: str, system: str | None = None) -> str:
    """Send a prompt to the LLM and return the response string.

    Args:
        prompt: text to send to the model.
        system: optional system instruction (e.g., model role).

    Returns:
        The model-generated response.

    Raises:
        RuntimeError: if GOOGLE_API_KEY is missing or the call fails after retries.
    """
    model_name = "gemini-llm"
    identifier = f"{system or ''}::{prompt}"
    cached = cache.get(model_name, identifier)
    if cached is not None:
        return cached

    if not _API_KEY:
        raise RuntimeError(
            "LLM client not configured. Provide GOOGLE_API_KEY in .env and implement the Gemini call."
        )

    _wait_for_rate_limit()

    model = SETTINGS.models.llm
    temperature = SETTINGS.llm.temperature

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            _last_call_time = time.time()
            client = _get_client()
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            text = response.text or ""
            cache.set(model_name, identifier, text)
            return text
        except Exception as exc:
            last_error = exc
            message = str(exc)
            retriable = (
                "429" in message
                or "quota" in message.lower()
                or isinstance(exc, errors.ServerError)
            )
            if retriable and attempt < 2:
                wait = 2 ** (attempt + 1)
                time.sleep(wait)
                continue
            raise

    raise RuntimeError(f"LLM call failed after retries: {last_error}")
