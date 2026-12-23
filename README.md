# IPO Research Assistant

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about IPO
**DRHP** (Draft Red Herring Prospectus) documents, **with page citations**, so every
answer can be checked against the source.

> **Status:** v5, a REST API (FastAPI) with a Streamlit chat app as its client, both
> running in Docker with one command, plus an evaluation set that measures quality.
> More versions are planned (see the end of this page).

## Example

```
You: What is the promoter shareholding before the offer?

Bot: Before the offer (pre-Issue), the Promoter holds 5,937,841,645 Equity Shares,
which constitutes 66.43% of the pre-Issue paid-up Equity Share capital (p. 103, p. 61).

Retrieved chunks (lower score = closer):
  - Jio DRHP.pdf | page 315 | score 0.423
  - Jio DRHP.pdf | page 103 | score 0.446
  ...
```

If the answer is not in the document, the bot says so instead of guessing.

## How it works

```
build_index.py:  PDF ─► load pages ─► split into chunks ─► embed ─► save FAISS index
answering:       question ─► search index (top 15 chunks) ─► prompt + Gemini ─► answer with pages

app.py (Streamlit UI) ──HTTP/JSON──► api.py (FastAPI) ──► rag/ (the RAG engine)
```

1. **Load:** read the PDF page by page with `pypdf`, keeping page numbers.
2. **Chunk:** join the pages and split them into ~1200-character overlapping chunks.
   Each chunk remembers the page(s) it came from (`page_start` to `page_end`).
3. **Embed:** turn each chunk into a vector with a local embedding model
   (`BAAI/bge-small-en-v1.5`, free and runs on CPU) and store it in a FAISS index.
4. **Retrieve:** embed the question and find the 15 closest chunks.
5. **Generate:** Gemini answers **only** from those chunks, citing a page for every fact.

## Tech stack

Python · LangChain · FAISS · Hugging Face sentence-transformers (bge-small) ·
Google Gemini · pypdf · FastAPI · Streamlit · Docker

## Setup

Requires Python 3.12+ and a free [Google AI Studio](https://aistudio.google.com) API key.

```bash
git clone https://github.com/AshishGit22/IPO_Research_Assistant.git
cd IPO_Research_Assistant

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then put your Gemini key in .env
```

## Run with Docker (easiest)

Requires only [Docker Desktop](https://www.docker.com/products/docker-desktop/) and a
Gemini API key: no Python setup needed.

```bash
git clone https://github.com/AshishGit22/IPO_Research_Assistant.git
cd IPO_Research_Assistant
cp .env.example .env                 # then put your Gemini key in .env

mkdir -p data/pdfs                   # put one or more DRHP PDFs in data/pdfs/
docker compose run --rm api python build_index.py   # build the index (one time)

docker compose up --build            # start the API + chat page
```

- Chat page: http://localhost:8501
- API docs: http://localhost:8000/docs
- Stop: `Ctrl+C`, then `docker compose down`

How it is set up:
- One image (`Dockerfile`) runs both services; it installs the CPU-only PyTorch, so no
  GPU libraries are downloaded.
- `docker-compose.yml` starts the `api` and `ui` containers. The UI reaches the API by its
  service name (`http://api:8000`) and starts only after the API's `/health` check passes.
- `data/` (PDFs + index) is shared from your machine, the API key is passed in from `.env`
  at run time (never stored in the image), and the embedding model is cached in a volume.

## Usage (without Docker)

1. Put one or more DRHP PDFs in `data/pdfs/` (PDFs are not included in this repo;
   DRHPs are published on the SEBI website).
2. Build the index (about a minute per DRHP):
   ```bash
   python build_index.py
   ```
3. Start the API (terminal 1):
   ```bash
   uvicorn api:app
   ```
   Interactive API docs: http://127.0.0.1:8000/docs
4. Start the chat page (terminal 2), which opens at http://localhost:8501:
   ```bash
   streamlit run app.py
   ```
   Or skip both and chat in the terminal: `python ask.py`

### API endpoints

| Method | Endpoint | Body | Returns |
|---|---|---|---|
| GET | `/health` | none | `{"status": "ok", "index_loaded": true, "chunks": 2015}` |
| POST | `/ask` | `{"question": "..."}` | `{"answer": "...", "sources": [{"source", "pages", "score"}]}` |
| POST | `/ingest` | a PDF file (multipart upload) | `{"message": "Indexed ...", "pdfs": 1, "chunks": 2015}` |

Errors use standard status codes: `400` empty question or non-PDF upload, `422` wrong
request shape, `503` no index yet or the LLM is unavailable (e.g. quota used up).

```bash
curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What percentage does the promoter hold before the issue?"}'
```

All settings (chunk size, number of chunks retrieved, model names) are in [config.py](config.py).

## Evaluation

`eval/questions.csv` holds 24 questions with answers checked by hand in the DRHP
(number, text, and "not found" questions). Two scripts measure the two halves of RAG
separately, so a failure can be traced to search or to the LLM:

```bash
python -m eval.score_retrieval   # search only, free: is an expected page in the top chunks?
python -m eval.score_answers     # search + Gemini: does the answer contain the key facts?
```

| Setting | Retrieval hit rate | Answer score* |
|---|---|---|
| `TOP_K = 4` | 45% (9/20) | 5/6 |
| `TOP_K = 15` (current) | 65% (13/20) | 6/6 |

\* Answer score is run on 6 questions (2 per type) to stay within the Gemini free tier.

Hit rate stopped improving after 15 chunks (20 chunks also gave 65%), so `TOP_K = 15`
was kept. The remaining misses are mostly questions about financial tables.

## Project structure

```
├── Dockerfile           Image recipe: Python + packages + code
├── docker-compose.yml   Runs the api and ui containers together
├── config.py            All settings in one place
├── build_index.py       Entry point: PDFs → index
├── api.py               Entry point: REST API (FastAPI): /health, /ask, /ingest
├── app.py               Entry point: chat in the browser (Streamlit), calls the API
├── ask.py               Entry point: chat in the terminal
├── eval/
│   ├── questions.csv        Test questions with expected answers and pages
│   ├── score_retrieval.py   Retrieval hit rate (no LLM calls)
│   └── score_answers.py     Answer score (calls Gemini)
├── rag/
│   ├── load_pdf.py      PDF → pages (with page numbers)
│   ├── chunker.py       Pages → overlapping chunks (with page ranges)
│   ├── vector_store.py  Embed, save, load and search the FAISS index
│   ├── prompt.py        The instructions given to Gemini
│   └── answer.py        Question → search → prompt → Gemini → answer
└── data/                PDFs and index (not in Git)
```

Each file in `rag/` does one job and can be tested on its own, e.g. `python -m rag.chunker`.
`api.py` and `ask.py` contain no RAG logic: both only call functions from `rag/`.
`app.py` doesn't use `rag/` at all: it only talks to the API over HTTP.

## Known limitations

- **Tables:** `pypdf` flattens tables into jumbled text, so questions about figures in
  tables are sometimes answered as "not found".
- **Vocabulary:** search works best with the DRHP's own wording. "Revenue from
  operations in Fiscal 2025" works; "turnover in FY25" may not.
- No chat memory yet: the chat history is shown on screen, but each question is
  answered on its own (a follow-up like "and in Fiscal 2024?" is not understood).

## Planned

Hybrid search, reranking and better table handling · LangGraph agent with chat memory.
