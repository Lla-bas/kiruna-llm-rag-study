"""Interface for the local vector store.

Create an index, add documents, and search for the most relevant chunks
for a query.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Document:
    """A document chunk with text and metadata."""
    text: str
    metadata: dict


class VectorStore:
    """Local vector index for a document collection."""

    def __init__(self, collection_name: str) -> None:
        self.collection_name = collection_name

    def add_documents(self, documents: list[Document]) -> None:
        """Add documents to the index (compute embeddings and index them)."""
        raise RuntimeError("Vector store not configured. Choose and implement the local vector database.")

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        """Return the top_k most relevant chunks for the query."""
        raise RuntimeError("Vector store not configured. Choose and implement the local vector database.")
