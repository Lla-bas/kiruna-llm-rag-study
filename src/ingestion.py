"""Document loading, character-based chunking, and per-collection indexing."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import SETTINGS, CollectionConfig, Settings
from src.vectorstore import Document, VectorStore

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_file_documents(file_path: str | Path, collection_name: str) -> list[Document]:
    """Load a .pdf, .txt, or .md file into one or more Documents with metadata."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document format: {path.suffix}")

    base_meta = {
        "collection": collection_name,
        "source": path.as_posix(),
        "filename": path.name,
    }

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        docs: list[Document] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        text=text,
                        metadata={**base_meta, "page": page_num},
                    )
                )
        return docs

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [Document(text=text, metadata=base_meta)]


def load_collection_documents(
    collection_dir: str | Path,
    collection_name: str,
) -> list[Document]:
    """Load all supported documents from a collection directory in sorted order."""
    directory = Path(collection_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Collection directory not found: {directory}")

    files = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    documents: list[Document] = []
    for file_path in files:
        documents.extend(load_file_documents(file_path, collection_name))
    return documents


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = SETTINGS.chunk.size,
    chunk_overlap: int = SETTINGS.chunk.overlap,
) -> list[Document]:
    """Split documents into character-based chunks preserving source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunked: list[Document] = []
    per_source_counter: dict[str, int] = {}

    for doc in documents:
        source_key = str(doc.metadata.get("source", ""))
        next_idx = per_source_counter.get(source_key, 0)
        for piece in splitter.split_text(doc.text):
            meta = dict(doc.metadata)
            meta["chunk_index"] = next_idx
            chunked.append(Document(text=piece, metadata=meta))
            next_idx += 1
        per_source_counter[source_key] = next_idx

    return chunked


def index_collection(
    collection: CollectionConfig,
    *,
    embeddings: Embeddings | None = None,
    persist_root: str | Path | None = None,
    chunk_size: int = SETTINGS.chunk.size,
    chunk_overlap: int = SETTINGS.chunk.overlap,
    reset: bool = True,
) -> VectorStore:
    """Load, chunk, and index all documents for a single collection."""
    raw_docs = load_collection_documents(collection.dir, collection.name)
    chunks = chunk_documents(
        raw_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    store = VectorStore(
        collection.name,
        embeddings=embeddings,
        persist_root=persist_root,
    )
    if reset:
        store.clear()
    store.add_documents(chunks)
    return store


def index_all_collections(
    *,
    settings: Settings = SETTINGS,
    embeddings: Embeddings | None = None,
    persist_root: str | Path | None = None,
    reset: bool = True,
) -> dict[str, VectorStore]:
    """Build separate local vector indices for every configured collection."""
    stores: dict[str, VectorStore] = {}
    for col in settings.collections:
        stores[col.name] = index_collection(
            col,
            embeddings=embeddings,
            persist_root=persist_root,
            chunk_size=settings.chunk.size,
            chunk_overlap=settings.chunk.overlap,
            reset=reset,
        )
    return stores


if __name__ == "__main__":
    index_all_collections()
