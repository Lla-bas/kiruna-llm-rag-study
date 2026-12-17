"""RAG pipeline interface."""

from __future__ import annotations


def rag_answer(question: str, collection_name: str = "tecnico") -> str:
    """Answer a question using RAG on the specified collection."""
    raise RuntimeError("RAG pipeline not yet implemented.")
