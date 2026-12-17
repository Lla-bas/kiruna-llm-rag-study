# A3 Kiruna — LLM for Software Engineering (a.y. 2026-2027)

## Team members

- Michelangelo Ungolo, s349109
- Miriana Sette, s
- Simone , s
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

## Notes

- API keys never go on GitHub (only `.env.example`).
- Shared parameters live in `config.yaml`; do not change them without telling the team.
- Each member adds their own dependencies to `requirements.txt` when needed.
- Simone chooses the local vector database and implements `src/vectorstore.py`.
