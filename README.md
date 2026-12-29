# A3 Kiruna — LLM for Software Engineering (a.y. 2026-2027)

## Team members

- Michelangelo Ungolo, s349109
- Miriana Sette, s
- Simone Orlando, s362064
- 
- 

## About this project

Course project for **LLM for Software Engineering** (Politecnico di Torino, a.y. 2026-2027), track **A3: Investigating the Impact of Data Curation on LLMs: The Kiruna Case Study**.

Kiruna, Sweden, is undergoing urban relocation due to mining-induced ground subsidence. This project studies how the composition of archival document collections affects the accuracy and completeness of LLM-generated answers about Kiruna, and how RAG-based answers compare with those generated without external documents.

The system implements three configurations, each tested on both document collections:

1. **Baseline** — an LLM answering questions without external documents.
2. **One RAG** — a basic RAG pipeline using an existing framework (e.g., LangChain or LlamaIndex).
3. **Two RAG configurations** — two RAG configurations using the different document collections, with the same model and retrieval settings.

The two document collections (technical/institutional vs. historical/socio-cultural) are used to analyze whether different sources lead to different perspectives on Kiruna's urban transformation. All three systems are evaluated on both collections so results are comparable.

The dataset consists of at least 30–50 publicly available documents organized into two collections, plus at least 20 evaluation questions covering both perspectives.

## Setup

The project uses **`uv`** to manage the Python environment and dependencies.

1. Install `uv` if missing: https://github.com/astral-sh/uv
2. Create the virtual environment and install dependencies:

   ```bash
   uv venv
   uv pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your own Google AI Studio (Gemini) API key:

   ```bash
   cp .env.example .env
   ```

   Each team member uses their **own** API key. Never commit `.env` with a real key.

4. Verify the model names in `config.yaml` match those available in AI Studio before writing code that calls the API.

## Run the tests

From the repository root:

```bash
uv run pytest tests/test_skeleton.py
```

Tests verify that configuration loads, essential folders exist, the disk cache works, and the stub contracts (for Miriana and Simone) raise `NotImplementedError` as expected.

## Embedder & Vector Store

- **Local Vector DB:** **FAISS** (`faiss-cpu` integrated with LangChain) using exact **cosine similarity** (unit L2-normalized vectors over `IndexFlatIP`), persisted as separate indices per collection under `.cache/vectorstores/<collection_name>/`.
- **Embeddings & Quota Protection:** `src/embedder.py` wraps `gemini-embedding-2` (`CachedGeminiEmbeddings`) with per-chunk disk caching in `.cache/`, batched requests, rate limiting, and exponential-backoff retries.
- **Supported Formats & Chunking:** `src/ingestion.py` loads `.pdf` (preserving 1-based `page` metadata), `.txt`, and `.md` (UTF-8), applies character-based chunking from `config.yaml` (`chunk.size`, `chunk.overlap`), and builds an isolated index for each configured collection.

### Commands

Run all offline tests (no API key required, zero quota consumed):

```bash
pytest
```

Run the opt-in live end-to-end test with `Gemini Embedding 2` (requires `GOOGLE_API_KEY` in `.env`):

```bash
# macOS / Linux
RUN_LIVE_GEMINI_TESTS=1 pytest tests/test_vectorstore_pipeline.py -k live

# Windows PowerShell
$env:RUN_LIVE_GEMINI_TESTS="1"; pytest tests/test_vectorstore_pipeline.py -k live; Remove-Item Env:\RUN_LIVE_GEMINI_TESTS
```

Index all configured collections (`data/collection_tecnico` and `data/collection_socio_culturale`):

```bash
python -m src.ingestion
```

## Notes

- API keys never go on GitHub (only `.env.example`).
- Shared parameters live in `config.yaml`; do not change them without telling the team.
- Each member adds their own dependencies to `requirements.txt` when needed.
- Simone chooses the local vector database and implements `src/vectorstore.py`.
