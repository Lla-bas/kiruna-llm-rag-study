"""Offline unit tests and opt-in live test for embedder, vectorstore, and ingestion."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.cache import DiskCache
from src.config import SETTINGS, CollectionConfig
from src.embedder import CachedGeminiEmbeddings
from src.ingestion import (
    chunk_documents,
    index_collection,
    load_collection_documents,
)
from src.vectorstore import VectorStore

TOPIC_KEYWORDS: list[tuple[str, ...]] = [
    ("subsidence", "mining", "lkab", "ore", "deformation", "fracture", "underground"),
    ("railway", "highway", "e10", "infrastructure", "sewage", "district", "engineering"),
    ("church", "wooden", "heritage", "gothic", "bell", "altarpiece", "1912"),
    ("sami", "reindeer", "herding", "pasture", "indigenous", "migration", "gabna"),
]


def _write_minimal_pdf(path: Path, pages: list[str]) -> None:
    """Write a valid multi-page PDF 1.4 file readable by pypdf without extra deps."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []
    content_ids: list[int] = []

    for text in pages:
        safe = (
            text.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        lines = [safe[i : i + 75] for i in range(0, len(safe), 75)] or [""]
        ops = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
        for idx, line in enumerate(lines):
            if idx == 0:
                ops.append(f"({line}) Tj")
            else:
                ops.append(f"T* ({line}) Tj")
        ops.append("ET")
        stream_data = "\n".join(ops).encode("latin-1")
        cid = add_obj(
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
            + stream_data
            + b"\nendstream"
        )
        content_ids.append(cid)
        pid = add_obj(b"")
        page_ids.append(pid)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    pages_id = add_obj(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")
    )

    for pid, cid in zip(page_ids, content_ids, strict=True):
        objects[pid - 1] = (
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {cid} 0 R >>"
        ).encode("latin-1")

    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("latin-1"))

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("latin-1"))
        buf.extend(obj)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    path.write_bytes(bytes(buf))


def _fake_topic_embed_batch(texts: list[str]) -> list[list[float]]:
    """Deterministic unnormalized embedding function mapping the 4 Kiruna topics."""
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        # Intentionally unnormalized magnitudes so VectorStore L2 normalization is tested
        vec = [float(sum(lower.count(k) for k in group)) * 3.5 for group in TOPIC_KEYWORDS]
        if not any(vec):
            vec = [0.5, 0.5, 0.5, 0.5]
        vectors.append(vec)
    return vectors


def _create_dummy_kiruna_corpus(base_dir: Path) -> tuple[CollectionConfig, CollectionConfig]:
    """Create 4 dummy Kiruna documents (including PDFs) across 2 collections."""
    tech_dir = base_dir / "collection_tecnico"
    socio_dir = base_dir / "collection_socio_culturale"
    tech_dir.mkdir(parents=True, exist_ok=True)
    socio_dir.mkdir(parents=True, exist_ok=True)

    _write_minimal_pdf(
        tech_dir / "lkab_subsidence_report.pdf",
        pages=[
            (
                "LKAB Geotechnical Report 2024. Underground sublevel caving of the "
                "Kiirunavaara iron ore body induces progressive ground subsidence and "
                "hanging-wall fracture propagation toward the historic city footprint. "
                "Deformation monitoring confirms GPS strain thresholds require phased "
                "evacuation of the western mining deformation zone before 2028."
            ),
            (
                "Page two details microseismic sensor arrays installed by LKAB engineers "
                "to track underground ore extraction cavities, subsidence angles, and "
                "structural stability margins for municipal buildings."
            ),
        ],
    )

    (tech_dir / "infrastructure_realignment.txt").write_text(
        (
            "Municipal Engineering Plan: Relocation of the E10 highway, iron-ore "
            "railway corridor, district heating pipes, and high-voltage sewage pumping "
            "stations to the new eastern town centre three kilometres east of the mine. "
            "Civil engineering contractors scheduled foundation piling across permafrost "
            "soils for the new civic square infrastructure."
        ),
        encoding="utf-8",
    )

    _write_minimal_pdf(
        socio_dir / "kiruna_church_heritage.pdf",
        pages=[
            (
                "Cultural Heritage Dossier: Kiruna Church, designed by Gustaf Wickman "
                "in 1912 in Gothic Revival wooden style with Sami-inspired motifs and "
                "Prince Eugen's altarpiece, represents the spiritual heart of residents. "
                "Moving the wooden church and its freestanding bell tower intact along "
                "specially widened roads preserves collective memory and local identity."
            )
        ],
    )

    (socio_dir / "sami_reindeer_narratives.md").write_text(
        (
            "# Indigenous Sami Perspectives on Kiruna's Relocation\n\n"
            "Members of the Gabna and Laevas Sami reindeer herding communities report "
            "that relocating urban districts and industrial corridors fragments vital "
            "seasonal reindeer migration routes and winter lichen pasture lands, "
            "threatening centuries-old indigenous livelihoods and cultural continuity."
        ),
        encoding="utf-8",
    )

    return (
        CollectionConfig(name="tecnico", dir=str(tech_dir)),
        CollectionConfig(name="socio_culturale", dir=str(socio_dir)),
    )


def test_pdf_and_text_loading_and_character_chunking(tmp_path: Path):
    tech_cfg, socio_cfg = _create_dummy_kiruna_corpus(tmp_path)

    tech_docs = load_collection_documents(tech_cfg.dir, tech_cfg.name)
    socio_docs = load_collection_documents(socio_cfg.dir, socio_cfg.name)

    # 2 pages from technical PDF + 1 technical TXT = 3 raw docs
    assert len(tech_docs) == 3
    pdf_pages = [d for d in tech_docs if d.metadata["filename"] == "lkab_subsidence_report.pdf"]
    assert [d.metadata["page"] for d in pdf_pages] == [1, 2]
    assert all(d.metadata["collection"] == "tecnico" for d in tech_docs)

    # Test character chunking with explicit small size to verify overlap & chunk_index
    small_chunks = chunk_documents(tech_docs, chunk_size=140, chunk_overlap=30)
    assert len(small_chunks) > len(tech_docs)
    assert all(len(c.text) <= 140 for c in small_chunks)

    pdf_chunks = [
        c for c in small_chunks if c.metadata["filename"] == "lkab_subsidence_report.pdf"
    ]
    assert [c.metadata["chunk_index"] for c in pdf_chunks] == list(range(len(pdf_chunks)))
    assert pdf_chunks[0].metadata["page"] == 1

    # Also verify default SETTINGS chunk parameters (512 / 64)
    default_chunks = chunk_documents(socio_docs)
    assert all(len(c.text) <= SETTINGS.chunk.size for c in default_chunks)


def test_embedder_per_item_disk_cache_avoids_duplicate_calls(tmp_path: Path):
    local_cache = DiskCache(str(tmp_path / "cache"))
    embedder = CachedGeminiEmbeddings(
        cache_store=local_cache,
        batch_size=2,
        min_interval_s=0.0,
        batch_embed_fn=_fake_topic_embed_batch,
    )

    texts = [
        "Underground LKAB mining subsidence fracture",
        "Relocating the wooden Kiruna church heritage",
        "Sami reindeer herding migration pasture",
    ]
    vecs_1 = embedder.embed_documents(texts)
    assert len(vecs_1) == 3
    # 3 items with batch_size=2 -> 2 batch calls
    assert embedder.api_calls == 2

    # Second run with identical texts -> 0 backend calls
    vecs_2 = embedder.embed_documents(texts)
    assert vecs_2 == vecs_1
    assert embedder.api_calls == 2

    # Third run with 2 cached + 1 new text -> only 1 batch call for the 1 new item
    vecs_3 = embedder.embed_documents([texts[0], "New E10 highway railway engineering", texts[2]])
    assert len(vecs_3) == 3
    assert embedder.api_calls == 3


def test_faiss_cosine_retrieval_isolation_and_persistence(tmp_path: Path):
    tech_cfg, socio_cfg = _create_dummy_kiruna_corpus(tmp_path)
    local_cache = DiskCache(str(tmp_path / "cache"))
    persist_root = tmp_path / "vectorstores"

    embedder = CachedGeminiEmbeddings(
        cache_store=local_cache,
        min_interval_s=0.0,
        batch_embed_fn=_fake_topic_embed_batch,
    )

    index_collection(tech_cfg, embeddings=embedder, persist_root=persist_root)
    index_collection(socio_cfg, embeddings=embedder, persist_root=persist_root)

    # Reload from disk into brand-new VectorStore instances
    tech_store = VectorStore("tecnico", embeddings=embedder, persist_root=persist_root)
    socio_store = VectorStore("socio_culturale", embeddings=embedder, persist_root=persist_root)

    tech_hits = tech_store.search("underground mining ore subsidence deformation", top_k=2)
    assert len(tech_hits) >= 1
    assert tech_hits[0].metadata["collection"] == "tecnico"
    assert tech_hits[0].metadata["filename"] == "lkab_subsidence_report.pdf"
    assert -1.01 <= tech_hits[0].metadata["score"] <= 1.01

    infra_hits = tech_store.search("E10 highway railway district sewage infrastructure", top_k=2)
    assert infra_hits[0].metadata["filename"] == "infrastructure_realignment.txt"
    assert all(h.metadata["collection"] == "tecnico" for h in infra_hits)

    church_hits = socio_store.search("1912 wooden church bell tower heritage altarpiece", top_k=2)
    assert church_hits[0].metadata["collection"] == "socio_culturale"
    assert church_hits[0].metadata["filename"] == "kiruna_church_heritage.pdf"
    assert church_hits[0].metadata["page"] == 1

    sami_hits = socio_store.search("indigenous Sami reindeer herding migration pasture", top_k=2)
    assert sami_hits[0].metadata["filename"] == "sami_reindeer_narratives.md"
    assert all(h.metadata["collection"] == "socio_culturale" for h in sami_hits)

    # Verify LangChain VectorStoreRetriever compatibility
    retriever = socio_store.as_retriever(top_k=1)
    lc_docs = retriever.invoke("Sami reindeer pasture fragmentation")
    assert len(lc_docs) == 1
    assert lc_docs[0].metadata["filename"] == "sami_reindeer_narratives.md"


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_GEMINI_TESTS") != "1",
    reason="Opt-in live Gemini Embedding 2 test (set RUN_LIVE_GEMINI_TESTS=1).",
)
def test_live_gemini_embedding_end_to_end_and_zero_call_cache(tmp_path: Path):
    tech_cfg, socio_cfg = _create_dummy_kiruna_corpus(tmp_path)
    live_cache = DiskCache(str(tmp_path / "live_cache"))
    persist_root = tmp_path / "live_vectorstores"

    embedder_run1 = CachedGeminiEmbeddings(
        cache_store=live_cache,
        load_env=True,
    )

    tech_store = index_collection(
        tech_cfg,
        embeddings=embedder_run1,
        persist_root=persist_root,
    )
    socio_store = index_collection(
        socio_cfg,
        embeddings=embedder_run1,
        persist_root=persist_root,
    )
    assert embedder_run1.api_calls >= 2

    q_tech = "underground iron ore mining subsidence and deformation zone"
    q_socio = "indigenous Sami reindeer herding migration routes and pastures"

    hit_tech = tech_store.search(q_tech, top_k=2)
    assert hit_tech[0].metadata["collection"] == "tecnico"
    assert hit_tech[0].metadata["filename"] == "lkab_subsidence_report.pdf"

    hit_socio = socio_store.search(q_socio, top_k=2)
    assert hit_socio[0].metadata["collection"] == "socio_culturale"
    assert hit_socio[0].metadata["filename"] == "sami_reindeer_narratives.md"

    calls_after_run1 = embedder_run1.api_calls
    assert calls_after_run1 >= 4

    # Second run with fresh embedder sharing the same DiskCache -> 0 API calls
    embedder_run2 = CachedGeminiEmbeddings(
        cache_store=live_cache,
        load_env=True,
    )
    tech_store_2 = index_collection(
        tech_cfg,
        embeddings=embedder_run2,
        persist_root=tmp_path / "live_vectorstores_run2",
    )
    socio_store_2 = index_collection(
        socio_cfg,
        embeddings=embedder_run2,
        persist_root=tmp_path / "live_vectorstores_run2",
    )
    hit_tech_2 = tech_store_2.search(q_tech, top_k=2)
    hit_socio_2 = socio_store_2.search(q_socio, top_k=2)

    assert embedder_run2.api_calls == 0
    assert hit_tech_2[0].metadata["filename"] == "lkab_subsidence_report.pdf"
    assert hit_socio_2[0].metadata["filename"] == "sami_reindeer_narratives.md"
