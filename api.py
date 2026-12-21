"""
api.py — ENTRY POINT: the RAG pipeline as a web API (FastAPI).

Run:   uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs

Like app.py and ask.py, this file has no RAG logic: it only calls rag/ code.
"""

from fastapi import FastAPI, HTTPException
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleRateLimitError,
)
from pydantic import BaseModel

from config import INDEX_DIR
from rag.answer import answer_question
from rag.vector_store import load_vector_store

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
