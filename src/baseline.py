"""Baseline: LLM answering questions without external documents.

Calls call_llm without documents and saves the response in results/baseline/.
"""

from __future__ import annotations

from pathlib import Path

from src.config import SETTINGS
from src.llm_client import call_llm
from src.utils import ensure_dir, write_text


def baseline_answer(question: str, question_id: str | None = None) -> str:
    """Answer a question using only the model's knowledge (no external documents).

    Args:
        question: the question text.
        question_id: optional id to name the saved result file.

    Returns:
        The model-generated response.
    """
    response = call_llm(question)

    results_dir = Path(SETTINGS.paths.results_dir) / "baseline"
    ensure_dir(results_dir)
    fname = f"{question_id or 'question'}.txt"
    write_text(results_dir / fname, response)

    return response
