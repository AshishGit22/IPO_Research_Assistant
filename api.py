"""
api.py — ENTRY POINT: the RAG pipeline as a web API (FastAPI).

Run:   uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs

Like app.py and ask.py, this file has no RAG logic: it only calls rag/ code.
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleRateLimitError,
)
from pydantic import BaseModel

from config import INDEX_DIR, PDF_DIR
from rag.answer import answer_question
from rag.chunker import chunk_pages
from rag.load_pdf import load_all_pdfs
from rag.vector_store import build_vector_store, load_vector_store, save_vector_store

app = FastAPI(title="IPO Research Assistant API")

# Load the index ONCE, when the server starts.
# If it hasn't been built yet, keep None: the API still starts, and /ask says why it can't answer.
if (INDEX_DIR / "index.faiss").exists():
    store = load_vector_store()
else:
    store = None


class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    source: str
    pages: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class IngestResponse(BaseModel):
    message: str
    pdfs: int
    chunks: int


@app.get("/health")
def health():
    """Check that the API is running, and whether the index is loaded."""
    return {
        "status": "ok",
        "index_loaded": store is not None,
        "chunks": store.index.ntotal if store is not None else 0,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer a question about the DRHP, with page sources."""
    question = request.question.strip()

    # 400: the client's fault (the shape is right, but the content is useless)
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # 503: we can't answer yet (not a bug, just not ready)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="No index found. Run `python build_index.py`, then restart the API.",
        )

    try:
        return answer_question(question, store)
    except GoogleRateLimitError:
        # 503: Gemini quota used up. Temporary, so the client should try later.
        raise HTTPException(
            status_code=503,
            detail="The language model's quota is used up. Please try again later.",
        )
    except ChatGoogleGenerativeAIError as error:
        # 503: any other Gemini problem (network, outage, ...)
        raise HTTPException(
            status_code=503,
            detail=f"The language model is unavailable right now: {type(error).__name__}",
        )
    # Anything else is a real bug: FastAPI turns it into a 500 and logs the traceback.


@app.post("/ingest", response_model=IngestResponse)
def ingest(file: UploadFile = File(...)):
    """Upload a DRHP PDF, then rebuild the index from ALL PDFs (takes about a minute per DRHP)."""
    global store  # we replace the index that /ask uses

    # Keep only the file name (never trust a path sent by a client).
    filename = Path(file.filename or "").name

    # 400: the client sent something that is not a PDF
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")
    content = file.file.read()
    if not content.startswith(b"%PDF"):  # every real PDF file starts with these bytes
        raise HTTPException(status_code=400, detail="This file is not a valid PDF.")

    # 1. Save it next to the other DRHPs (a file with the same name is replaced)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    (PDF_DIR / filename).write_bytes(content)

    # 2-5. The same steps as build_index.py, for all PDFs in the folder
    pages = load_all_pdfs(PDF_DIR)
    chunks = chunk_pages(pages)
    new_store = build_vector_store(chunks)
    save_vector_store(new_store)

    # 6. Swap in the new index: the next /ask uses it, no restart needed
    store = new_store

    return {
        "message": f"Indexed {filename}",
        "pdfs": len(list(PDF_DIR.glob("*.pdf"))),
        "chunks": store.index.ntotal,
    }
