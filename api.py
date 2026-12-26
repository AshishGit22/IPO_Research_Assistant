"""
api.py — ENTRY POINT: the RAG pipeline as a web API (FastAPI).

Run:   uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs

Like app.py and ask.py, this file has no RAG logic: it only calls rag/ code.

v6: the API serves ONE DRHP at a time (the "active" one) from the DRHP library
(rag/library.py). Endpoints to list, select and upload DRHPs switch which one.
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleRateLimitError,
)
from pydantic import BaseModel

from rag.answer import answer_question
from rag.library import add_drhp, get_active, list_drhps, load_drhp, set_active

app = FastAPI(title="IPO Research Assistant API")

# The DRHP being researched, loaded ONCE when the server starts.
# If the library is empty, keep None: the API still starts, and /ask says why it can't answer.
active_name = get_active()
store = load_drhp(active_name) if active_name else None


def activate(name):
    """Load a DRHP's index and make it the one /ask uses (and remember it across restarts)."""
    global active_name, store
    store = load_drhp(name)
    active_name = name
    set_active(name)


class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    source: str
    pages: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    drhp: str  # which DRHP answered, so the client can show it


class SelectRequest(BaseModel):
    name: str


class LibraryResponse(BaseModel):
    drhps: list[str]
    active: str | None


class IngestResponse(BaseModel):
    message: str
    name: str
    already_in_library: bool
    chunks: int


@app.get("/health")
def health():
    """Check that the API is running, and which DRHP is loaded."""
    return {
        "status": "ok",
        "index_loaded": store is not None,
        "active": active_name,
        "chunks": store.index.ntotal if store is not None else 0,
    }


@app.get("/drhps", response_model=LibraryResponse)
def drhps():
    """List the DRHPs in the library, and which one is active."""
    return {"drhps": list_drhps(), "active": active_name}


@app.post("/drhps/select", response_model=LibraryResponse)
def select_drhp(request: SelectRequest):
    """Switch to another DRHP from the library (loads its saved index: seconds, no rebuild)."""
    # 404: the client asked for something that does not exist
    if request.name not in list_drhps():
        raise HTTPException(status_code=404, detail=f"'{request.name}' is not in the library.")
    activate(request.name)
    return {"drhps": list_drhps(), "active": active_name}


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
            detail="No DRHP loaded. Upload one with /ingest.",
        )

    try:
        result = answer_question(question, store)
        return {**result, "drhp": active_name}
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
    """Upload a DRHP PDF: add it to the library (builds its index, ~1-2 min) and make it active.

    If the same file is already in the library (under any name), it is NOT rebuilt:
    it is just selected.
    """
    # Keep only the file name (never trust a path sent by a client).
    filename = Path(file.filename or "").name

    # 400: the client sent something that is not a PDF
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")
    content = file.file.read()
    if not content.startswith(b"%PDF"):  # every real PDF file starts with these bytes
        raise HTTPException(status_code=400, detail="This file is not a valid PDF.")

    try:
        name, already = add_drhp(filename, content)
    except ValueError as error:
        # 409 Conflict: the request clashes with what is already there (same name, different file)
        raise HTTPException(status_code=409, detail=str(error))

    activate(name)  # the next /ask uses this DRHP, no restart needed
    message = f"{name} is already in your library: selected it." if already else f"Added {name} and selected it."
    return {
        "message": message,
        "name": name,
        "already_in_library": already,
        "chunks": store.index.ntotal,
    }
