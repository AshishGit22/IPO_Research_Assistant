# IPO Research Assistant

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about an IPO's
**DRHP** (Draft Red Herring Prospectus), **with page citations**, so every answer can
be checked against the source.

> **Status:** v6, hybrid search (keywords + meaning) with a reranker, measured on an
> evaluation set; a library of DRHPs where you research one at a time. Runs as a REST API
> (FastAPI) with a Streamlit chat page, both in Docker with one command.
> More versions are planned (see the end of this page).

## Example

```
Researching: Jio DRHP

You: What is the promoter shareholding before the offer?

Bot: Before the offer (pre-Issue), the Promoter holds 5,937,841,645 Equity Shares,
which constitutes 66.43% of the pre-Issue paid-up Equity Share capital (p. 103, p. 61).
```

If the answer is not in the document, the bot says so instead of guessing.

## How it works

```
Adding a DRHP:  PDF ─► load pages ─► split into chunks ─► embed ─► save its own FAISS index
Answering:      question ─┬─► FAISS (meaning)   ─┐
                          └─► BM25  (keywords)  ─┴─► pool ─► reranker ─► top 8 ─► Gemini ─► answer + pages

app.py (Streamlit UI) ──HTTP/JSON──► api.py (FastAPI) ──► rag/ (the RAG engine)
```

1. **Load:** read the PDF page by page with `pypdf`, keeping page numbers.
2. **Chunk:** join the pages and split them into ~1200-character overlapping chunks.
   Each chunk remembers the page(s) it came from and its section heading.
3. **Embed:** turn each chunk into a vector with a local model (`BAAI/bge-small-en-v1.5`,
   free, runs on CPU) and save it in a FAISS index, one index per DRHP.
4. **Retrieve (hybrid):** take the top 30 chunks by meaning (FAISS) and the top 30 by
   keywords (BM25: good at exact numbers and labels like "Total Assets").
5. **Rerank:** a small cross-encoder (`ms-marco-MiniLM-L-6-v2`) reads each question-chunk
   pair and keeps the best 8.
6. **Generate:** Gemini answers **only** from those 8 chunks, citing a page for every fact.

### One DRHP at a time: the library

You research one IPO at a time, so answers never mix companies. Every DRHP you add is
kept in a library (`data/library/<name>/`: its PDF and its own index), so switching back
to a DRHP later just loads its saved index (seconds, no rebuild). Uploading the same DRHP
again, even renamed or re-saved, is detected by a fingerprint of its **text** and skipped.

## Tech stack

Python · LangChain · FAISS · rank_bm25 · sentence-transformers (bge-small embeddings,
MiniLM cross-encoder) · Google Gemini · pypdf · FastAPI · Streamlit · Docker

## Run with Docker (easiest)

Requires only [Docker Desktop](https://www.docker.com/products/docker-desktop/) and a
free [Google AI Studio](https://aistudio.google.com) API key: no Python setup needed.

```bash
git clone https://github.com/AshishGit22/IPO_Research_Assistant.git
cd IPO_Research_Assistant
cp .env.example .env                 # then put your Gemini key in .env

docker compose up --build            # start the API + chat page
```

Open http://localhost:8501 and add a DRHP PDF with **Add a DRHP** in the sidebar
(DRHPs are published on the SEBI website; building its index takes 1-2 minutes).

- API docs: http://localhost:8000/docs
- Stop: `Ctrl+C`, then `docker compose down`

How it is set up:
- One image (`Dockerfile`) runs both services; it installs the CPU-only PyTorch, so no
  GPU libraries are downloaded.
- `docker-compose.yml` starts the `api` and `ui` containers. The UI reaches the API by its
  service name (`http://api:8000`) and starts only after the API's `/health` check passes.
- `data/` (the DRHP library) is shared from your machine, the API key is passed in from
  `.env` at run time (never stored in the image), and the models are cached in a volume.

## Run without Docker

Requires Python 3.12+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # then put your Gemini key in .env

uvicorn api:app                      # terminal 1: the API (docs at http://127.0.0.1:8000/docs)
streamlit run app.py                 # terminal 2: the chat page (http://localhost:8501)
```

Add a DRHP from the chat page's sidebar, or from the terminal:

```bash
python build_index.py "path/to/Meesho DRHP.pdf"   # add a DRHP to the library
python build_index.py                              # rebuild every index (after changing chunk settings)
python ask.py                                      # chat in the terminal with the selected DRHP
```

All settings (chunk size, search mode, reranker, number of chunks, models) are in
[config.py](config.py).

### API endpoints

| Method | Endpoint | Body | Returns |
|---|---|---|---|
| GET | `/health` | none | `{"status": "ok", "index_loaded": true, "active": "Jio DRHP", "chunks": 2015}` |
| GET | `/drhps` | none | `{"drhps": ["Jio DRHP", "Meesho DRHP"], "active": "Jio DRHP"}` |
| POST | `/drhps/select` | `{"name": "Meesho DRHP"}` | the library, with the new active DRHP |
| POST | `/ingest` | a PDF file (multipart upload) | `{"message", "name", "already_in_library", "chunks"}` |
| POST | `/ask` | `{"question": "..."}` | `{"answer", "sources": [{"source", "pages", "score"}], "drhp"}` |

Errors use standard status codes: `400` empty question or non-PDF upload, `404` unknown
DRHP, `409` a different file with the same name, `422` wrong request shape, `503` no DRHP
loaded or the LLM is unavailable (e.g. quota used up).

```bash
curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What percentage does the promoter hold before the issue?"}'
```

## Evaluation

`eval/questions.csv` holds 24 questions about the Jio DRHP, with answers checked by hand
(number, text, and "not found" questions). Two scripts measure the two halves of RAG
separately, so a failure can be traced to search or to the LLM:

```bash
python -m eval.score_retrieval               # search only, free: where does the right page rank?
python -m eval.score_retrieval hybrid        # compare search modes without editing config
python -m eval.score_answers                 # search + Gemini: does the answer contain the key facts?
```

**hit@k** = share of questions whose expected page is in the top k chunks. 20 of the 24
questions have an expected page; the 4 "not found" questions are checked only by the
answer score.

Every change below was kept only if the numbers improved:

| Setup | hit@1 | hit@4 | hit@8 | hit@15 | Answers* |
|---|---|---|---|---|---|
| Semantic search (FAISS), top 15 | 10% | 45% | 45% | 65% | 6/6 |
| + Hybrid (BM25 + FAISS, merged with RRF) | 30% | 50% | 65% | 75% | 6/6 |
| **+ MiniLM reranker, top 8 (current)** | **35%** | **60%** | **70%** | 75% | 5/6 |

\* Answer score is run on 6 questions (2 per type) to stay within the Gemini free tier.

- **Chosen trade-off:** the reranker sends 8 chunks to Gemini instead of 15 (about half
  the prompt tokens: lower cost and latency) and puts the right page nearer the top.
  Its cost: one known question (board structure) drops out of the top 8, so answers
  are 5/6 instead of 6/6.
- **Tried and rejected:** a larger reranker (`bge-reranker-base`: lower scores and
  ~19 s per question on CPU), and adding the section heading to the chunk text (no gain).
- **Still missed:** mostly figures in financial tables (see limitations).

## Project structure

```
├── Dockerfile           Image recipe: Python + packages + code
├── docker-compose.yml   Runs the api and ui containers together
├── config.py            All settings in one place
├── build_index.py       Entry point: add a DRHP to the library / rebuild indexes
├── api.py               Entry point: REST API (FastAPI)
├── app.py               Entry point: chat in the browser (Streamlit), calls the API
├── ask.py               Entry point: chat in the terminal
├── eval/
│   ├── questions.csv        Test questions with expected answers and pages
│   ├── score_retrieval.py   Retrieval hit@k (no LLM calls)
│   └── score_answers.py     Answer score (calls Gemini)
├── rag/
│   ├── load_pdf.py        PDF → pages (with page numbers)
│   ├── chunker.py         Pages → overlapping chunks (with page ranges and sections)
│   ├── vector_store.py    Embed, save, load and search a FAISS index
│   ├── keyword_search.py  BM25 keyword search over the same chunks
│   ├── reranker.py        Cross-encoder that re-sorts candidate chunks
│   ├── hybrid.py          retrieve(): the one search function (semantic / hybrid / rerank)
│   ├── library.py         The DRHP library: add, fingerprint, load, select
│   ├── prompt.py          The instructions given to Gemini
│   └── answer.py          Question → retrieve → prompt → Gemini → answer
└── data/library/        One folder per DRHP: PDF + index (not in Git)
```

Each file in `rag/` does one job and can be tested on its own, e.g. `python -m rag.hybrid`.
`api.py` and `ask.py` contain no RAG logic: both only call functions from `rag/`.
`app.py` doesn't use `rag/` at all: it only talks to the API over HTTP.

## Known limitations

- **Tables:** table rows are extracted cleanly, but a chunk of rows loses the table's
  column headers (which date each number belongs to), and the same row labels repeat
  across many financial tables. Questions about table figures are often missed.
- **Vocabulary:** search works best with the DRHP's own wording ("revenue from operations"
  rather than "turnover"); keyword search helps, but doesn't understand synonyms.
- **One active DRHP for everyone:** the selected DRHP lives in the API, so all users of one
  running app share it. Fine for a personal tool, not for a multi-user service.
- **No chat memory yet:** each question is answered on its own (a follow-up like
  "and in Fiscal 2024?" is not understood).

## Planned

LangGraph agent: route table questions to table-aware processing (column headers kept
with every chunk of rows) and remember the conversation for follow-up questions.
