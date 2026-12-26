"""
config.py — ALL project settings in one place.

Other files import from here, for example:
    from config import CHUNK_SIZE, PDF_DIR

Want to try a different chunk size or model? Change it HERE, nowhere else.
Secrets (the API key) are NOT written here. They are read from the .env file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# PROJECT_ROOT = the folder this config.py file lives in.
# Building paths from here means the code works no matter which folder
# you run it from.
PROJECT_ROOT = Path(__file__).parent

DATA_DIR = PROJECT_ROOT / "data"

# v6: the DRHP library. One folder per DRHP, each with its PDF and its own index:
#     data/library/Jio DRHP/Jio DRHP.pdf  +  data/library/Jio DRHP/index/
LIBRARY_DIR = DATA_DIR / "library"
EVAL_DRHP = "Jio DRHP"  # the eval questions are about this DRHP

# Old layout (v1-v5): one shared folder of PDFs and one index. Only used to
# copy existing data into the library (python -m rag.library migrate).
PDF_DIR = DATA_DIR / "pdfs"
INDEX_DIR = DATA_DIR / "index"

# ---------------------------------------------------------------------------
# Chunking (Step 5)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 1200     # max characters per chunk
CHUNK_OVERLAP = 200   # characters shared between neighbouring chunks
ADD_SECTION_HEADERS = False  # v6: start each chunk with "Section: <heading>" (needs a rebuild)

# ---------------------------------------------------------------------------
# Embeddings (Step 6) — runs locally, no API key needed
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# ---------------------------------------------------------------------------
# Search + answer (Steps 6 and 8)
# ---------------------------------------------------------------------------
TOP_K = 8             # how many chunks to fetch for each question

# v6: how to search. "semantic" = FAISS only (meaning).
#                    "hybrid"   = FAISS + BM25 keywords, merged with RRF.
SEARCH_MODE = "hybrid"
HYBRID_CANDIDATES = 50  # hybrid: how many results to take from EACH search before merging
RRF_K = 60              # hybrid: RRF smoothing constant (60 is the standard value)

# v6: reranking. A cross-encoder re-reads the candidates and re-sorts them.
USE_RERANKER = True
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small (~90 MB), runs on CPU
# RERANKER_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 30  # from EACH search: these are pooled, then the reranker picks TOP_K

# Gemini model name. If Google retires this model, pick a current one from
# the model list in Google AI Studio and change only this line.
LLM_MODEL = "gemini-3.5-flash"
LLM_TEMPERATURE = 0.0  # 0 = stick closely to the text, no creativity

# ---------------------------------------------------------------------------
# Secrets — read from .env, never written in code
# ---------------------------------------------------------------------------
# load_dotenv() reads the .env file and puts its lines into the environment
# (the settings every running program can see). os.getenv() then reads one.
load_dotenv(PROJECT_ROOT / ".env")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  # None if .env is missing

# ---------------------------------------------------------------------------
# API (v4) — where the Streamlit app finds the FastAPI backend
# ---------------------------------------------------------------------------
# Default = the API running on this computer (uvicorn api:app).
# Can be changed without touching code by setting API_URL in .env (useful in v5, Docker).
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
API_TIMEOUT = 180  # seconds to wait for an answer (Gemini can be slow)
INGEST_TIMEOUT = 900  # seconds to wait for an upload: building a DRHP's index takes minutes


# ---------------------------------------------------------------------------
# Quick self-test: run  python config.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Project root :", PROJECT_ROOT)
    print("PDF folder   :", PDF_DIR)
    print("Index folder :", INDEX_DIR)
    print("Chunk size   :", CHUNK_SIZE, "| overlap:", CHUNK_OVERLAP)
    print("Embedding    :", EMBEDDING_MODEL)
    print("LLM          :", LLM_MODEL)
    # Never print the key itself, only whether it was found.
    print("API key found:", "yes" if GOOGLE_API_KEY else "NO - check your .env file")
