"""Local FAISS vector store interface using cosine similarity.

Creates a persistent local index per collection, indexes document chunks,
and retrieves the top-k most relevant chunks via exact cosine similarity.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

from src.config import SETTINGS
from src.embedder import CachedGeminiEmbeddings
from src.utils import ensure_dir


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class _UnitNormEmbeddings(Embeddings):
    """Wrap an Embeddings instance so Inner Product in FAISS equals Cosine Similarity."""

    def __init__(self, base: Embeddings) -> None:
        self._base = base

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_l2_normalize(v) for v in self._base.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return _l2_normalize(self._base.embed_query(text))


@dataclass
class Document:
    """A document chunk with text and metadata."""

    text: str
    metadata: dict


class VectorStore:
    """Local FAISS cosine-similarity vector index for a document collection."""

    def __init__(
        self,
        collection_name: str,
        *,
        embeddings: Embeddings | None = None,
        persist_root: str | Path | None = None,
    ) -> None:
        self.collection_name = collection_name
        self._embeddings = embeddings
        root = (
            Path(persist_root)
            if persist_root is not None
            else Path(SETTINGS.paths.cache_dir) / "vectorstores"
        )
        self.index_dir = root / collection_name
        self._faiss: FAISS | None = None

    def _require_embeddings(self) -> Embeddings:
        if self._embeddings is None:
            default_emb = CachedGeminiEmbeddings()
            default_emb.ensure_configured()
            self._embeddings = default_emb
        elif isinstance(self._embeddings, CachedGeminiEmbeddings):
            self._embeddings.ensure_configured()
        return _UnitNormEmbeddings(self._embeddings)

    def _has_persisted_index(self) -> bool:
        return (self.index_dir / "index.faiss").is_file() and (
            self.index_dir / "index.pkl"
        ).is_file()

    def _load_if_needed(self, embeddings: Embeddings) -> FAISS:
        if self._faiss is None:
            if not self._has_persisted_index():
                raise RuntimeError(
                    f"Vector index for collection '{self.collection_name}' does not exist."
                )
            self._faiss = FAISS.load_local(
                str(self.index_dir),
                embeddings,
                allow_dangerous_deserialization=True,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
        return self._faiss

    def clear(self) -> None:
        """Remove in-memory and persisted index files for this collection."""
        self._faiss = None
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir)

    def add_documents(self, documents: list[Document]) -> None:
        """Compute embeddings, add documents to the FAISS index, and persist to disk."""
        embeddings = self._require_embeddings()
        if not documents:
            return

        lc_docs = [
            LCDocument(page_content=doc.text, metadata=dict(doc.metadata))
            for doc in documents
        ]

        if self._faiss is None and self._has_persisted_index():
            self._load_if_needed(embeddings)

        if self._faiss is None:
            self._faiss = FAISS.from_documents(
                lc_docs,
                embeddings,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
        else:
            self._faiss.add_documents(lc_docs)

        ensure_dir(self.index_dir)
        self._faiss.save_local(str(self.index_dir))

    def search(
        self,
        query: str,
        top_k: int = SETTINGS.retrieval.top_k,
    ) -> list[Document]:
        """Return the top_k most relevant chunks ordered by cosine similarity."""
        embeddings = self._require_embeddings()
        index = self._load_if_needed(embeddings)
        hits = index.similarity_search_with_score(query, k=top_k)

        results: list[Document] = []
        for lc_doc, score in hits:
            meta = dict(lc_doc.metadata)
            meta["score"] = float(score)
            results.append(Document(text=lc_doc.page_content, metadata=meta))
        return results

    def as_retriever(self, top_k: int | None = None) -> VectorStoreRetriever:
        """Return a LangChain VectorStoreRetriever backed by this FAISS index."""
        embeddings = self._require_embeddings()
        index = self._load_if_needed(embeddings)
        k = top_k if top_k is not None else SETTINGS.retrieval.top_k
        return index.as_retriever(search_kwargs={"k": k})
