from fastapi import FastAPI
from pydantic import BaseModel
from rag.answer import answer_question
from rag.vector_store import load_vector_store

app = FastAPI(title='IPO Research Assistant API')

store = load_vector_store()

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
    """check that the api is running"""
    return {'status':'ok'}

@app.post("/ask", response_model=AskResponse)   # ← NEW 3: the endpoint
def ask(request: AskRequest):
    """___ (write a one-line description)"""
    result = answer_question(request.question, store)          # ← NEW 4: question + store
    return result
