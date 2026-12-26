"""
reranker.py — ONE job: re-sort candidate chunks with a cross-encoder.

A cross-encoder reads the question and ONE chunk TOGETHER and gives a relevance
score (higher = more relevant). Precise but slow, so it only re-sorts a short
list of candidates that the fast searches (FAISS / BM25) already found.

Runs locally (no API key). The model (~90 MB) downloads on first use.

Test on its own:
    python -m rag.reranker "What were Jio's Total Non-Current Assets as at March 31, 2025?"
"""

import sys
import time

from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL

_model = None  # loaded once, then reused


def get_reranker():
    """Load the cross-encoder the first time it is needed, then reuse it."""
    global _model
    if _model is None:
        _model = CrossEncoder(RERANKER_MODEL, device="cpu")
    return _model


def rerank(question, results, k):
    """Re-sort [(Document, any_score), ...] by cross-encoder relevance.

    Returns the best k as [(Document, rerank_score), ...], best first.
    """
    if not results:
        return []
    docs = [doc for doc, _score in results]
    pairs = [(question, doc.page_content) for doc in docs]  # one (question, chunk) pair each
    scores = get_reranker().predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)[:k]
    return [(doc, float(score)) for doc, score in ranked]


if __name__ == "__main__":
    from rag.library import load_active
    from rag.vector_store import search

    question = sys.argv[1] if len(sys.argv) > 1 else "What were Jio's Total Non-Current Assets as at March 31, 2025?"
    store = load_active()

    candidates = search(store, question, k=30)
    print(f"FAISS top 5 (of 30 candidates) for: {question!r}")
    for doc, score in candidates[:5]:
        print(f"  distance {score:.3f} | pages {doc.metadata['page_start']}-{doc.metadata['page_end']}")

    start = time.time()
    reranked = rerank(question, candidates, k=5)
    print(f"\nAfter reranking the same 30 ({time.time() - start:.1f} s):")
    for doc, score in reranked:
        print(f"  rerank {score:7.3f} | pages {doc.metadata['page_start']}-{doc.metadata['page_end']}")
