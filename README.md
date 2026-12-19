# IPO Research Assistant

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about IPO
**DRHP** (Draft Red Herring Prospectus) documents, **with page citations**, so every
answer can be checked against the source.

> **Status:** v2, a chat app in the browser (Streamlit) plus a terminal version.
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
ask.py:          question ─► search index (top 4 chunks) ─► prompt + Gemini ─► answer with pages
```

1. **Load:** read the PDF page by page with `pypdf`, keeping page numbers.
2. **Chunk:** join the pages and split them into ~1200-character overlapping chunks.
   Each chunk remembers the page(s) it came from (`page_start` to `page_end`).
3. **Embed:** turn each chunk into a vector with a local embedding model
   (`BAAI/bge-small-en-v1.5`, free and runs on CPU) and store it in a FAISS index.
4. **Retrieve:** embed the question and find the 4 closest chunks.
5. **Generate:** Gemini answers **only** from those chunks, citing a page for every fact.

## Tech stack

Python · LangChain · FAISS · Hugging Face sentence-transformers (bge-small) ·
Google Gemini · pypdf · Streamlit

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

## Usage

1. Put one or more DRHP PDFs in `data/pdfs/` (PDFs are not included in this repo;
   DRHPs are published on the SEBI website).
2. Build the index (about a minute per DRHP):
   ```bash
   python build_index.py
   ```
3. Ask questions in the browser (opens a chat page at http://localhost:8501):
   ```bash
   streamlit run app.py
   ```
   or in the terminal:
   ```bash
   python ask.py
   ```

All settings (chunk size, number of chunks retrieved, model names) are in [config.py](config.py).

## Project structure

```
├── config.py            All settings in one place
├── build_index.py       Entry point: PDFs → index
├── app.py               Entry point: chat in the browser (Streamlit)
├── ask.py               Entry point: chat in the terminal
├── rag/
│   ├── load_pdf.py      PDF → pages (with page numbers)
│   ├── chunker.py       Pages → overlapping chunks (with page ranges)
│   ├── vector_store.py  Embed, save, load and search the FAISS index
│   ├── prompt.py        The instructions given to Gemini
│   └── answer.py        Question → search → prompt → Gemini → answer
└── data/                PDFs and index (not in Git)
```

Each file in `rag/` does one job and can be tested on its own, e.g. `python -m rag.chunker`.
`app.py` and `ask.py` contain no RAG logic: both only call `answer_question()` from `rag/answer.py`.

## Known limitations

- **Tables:** `pypdf` flattens tables into jumbled text, so questions about figures in
  tables are sometimes answered as "not found".
- **Vocabulary:** search works best with the DRHP's own wording. "Revenue from
  operations in Fiscal 2025" works; "turnover in FY25" may not.
- No chat memory yet: the chat history is shown on screen, but each question is
  answered on its own (a follow-up like "and in Fiscal 2024?" is not understood).

## Planned

Evaluation set with scores · FastAPI backend · Docker ·
hybrid search, reranking and better table handling · LangGraph agent with chat memory.
