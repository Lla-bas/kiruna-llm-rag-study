"""Skeleton tests for the A3 Kiruna project.

Run with: uv run pytest tests/test_skeleton.py

These tests verify the core foundations of the repository:
- configuration loads correctly
- essential folders exist
- disk cache works
- core modules raise clear errors when not configured

No call is made to the Google API (no API key required).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_config
from src.cache import cache
from src.llm_client import call_llm
from src.embedder import embed_texts
from src.vectorstore import VectorStore
from src.baseline import baseline_answer


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_config_loads_with_expected_keys():
    """config.yaml is readable and exposes the expected model and chunk parameters."""
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert cfg.models.llm == "gemini-3.5-flash-lite"
    assert cfg.models.embedder == "gemini-embedding-2"
    assert cfg.chunk.size == 512
    assert cfg.chunk.overlap == 64
    assert cfg.retrieval.top_k == 5


def test_essential_folders_exist():
    """All essential project folders are present."""
    folders = [
        "data",
        "src",
        "questions",
        "report",
        "results",
        "results/baseline",
        "results/baseline/tecnico",
        "results/baseline/socio_culturale",
        "results/one_rag",
        "results/one_rag/tecnico",
        "results/one_rag/socio_culturale",
        "results/two_rag",
        "results/two_rag/tecnico",
        "results/two_rag/socio_culturale",
        "tests",
    ]
    for folder in folders:
        assert (REPO_ROOT / folder).is_dir(), f"Missing folder: {folder}"


def test_cache_saves_and_retrieves():
    """Disk cache stores and returns a value correctly."""
    model = "test-model"
    identifier = "test-query-001"
    value = "test-response"

    cache.set(model, identifier, value)
    assert cache.get(model, identifier) == value
    assert cache.contains(model, identifier) is True


def test_llm_client_raises_when_not_configured():
    """call_llm raises RuntimeError when the LLM is not configured."""
    with pytest.raises(RuntimeError):
        call_llm("What is Kiruna?")


def test_embedder_raises_when_not_configured():
    """embed_texts raises RuntimeError when the embedder is not configured."""
    with pytest.raises(RuntimeError):
        embed_texts(["Kiruna is relocating due to mining."])


def test_vectorstore_raises_when_not_configured():
    """VectorStore raises RuntimeError when the vector database is not configured."""
    store = VectorStore("tecnico")
    with pytest.raises(RuntimeError):
        store.add_documents([])
    with pytest.raises(RuntimeError):
        store.search("query")


def test_baseline_raises_when_not_configured():
    """baseline_answer raises RuntimeError when the LLM is not configured."""
    with pytest.raises(RuntimeError):
        baseline_answer("What is Kiruna?")
