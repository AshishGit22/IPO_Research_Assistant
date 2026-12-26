"""
hybrid.py — ONE job: decide HOW to search, and merge results when using both searches.

retrieve() is the single search function the rest of the project calls.
It follows SEARCH_MODE in config.py:
    "semantic" -> FAISS only (meaning)
    "hybrid"   -> FAISS + BM25 keywords, merged with Reciprocal Rank Fusion (RRF)

RRF in one line: each chunk gets 1 / (RRF_K + rank) points from EACH list it appears in;
add the points, sort by total. A chunk ranked well in BOTH lists rises to the top.
Only ranks are used, so FAISS distances and BM25 scores never need to be compared.

Test on its own:
    python -m rag.hybrid "Total Non-Current Assets as at March 31, 2025"
"""

import sys

from config import HYBRID_CANDIDATES, RRF_K, SEARCH_MODE, TOP_K
from rag.keyword_search import build_keyword_index
from rag.vector_store import search

# The BM25 index is built once per store and reused (like @st.cache_resource).
_keyword_indexes = {}


def get_keyword_index(store):
    """Build the BM25 index the first time it is needed for this store, then reuse it."""
    if id(store) not in _keyword_indexes:
        _keyword_indexes[id(store)] = build_keyword_index(store)
    return _keyword_indexes[id(store)]


def rrf_merge(result_lists, k, rrf_k=RRF_K):
    """Merge several ranked lists of (Document, score) into one list of (Document, rrf_score)."""
    points = {}  # chunk id -> total RRF points
    docs = {}    # chunk id -> Document
    for results in result_lists:
        for rank, (doc, _score) in enumerate(results, start=1):
            points[doc.id] = points.get(doc.id, 0.0) + 1.0 / (rrf_k + rank)
            docs[doc.id] = doc
    best = sorted(points, key=points.get, reverse=True)[:k]
    return [(docs[doc_id], points[doc_id]) for doc_id in best]


def retrieve(store, question, k=TOP_K, mode=SEARCH_MODE):
    """Return the top k chunks as [(Document, score), ...], best first.

    Score meaning depends on the mode:
      semantic: FAISS distance (LOWER = closer)
      hybrid:   RRF points     (HIGHER = better)
    """
    if mode == "semantic":
        return search(store, question, k=k)

    if mode == "hybrid":
        candidates = max(k, HYBRID_CANDIDATES)
        semantic_results = search(store, question, k=candidates)
        keyword_results = get_keyword_index(store).search(question, k=candidates)
        return rrf_merge([semantic_results, keyword_results], k=k)

    raise ValueError(f"Unknown SEARCH_MODE: {mode!r} (use 'semantic' or 'hybrid')")


if __name__ == "__main__":
    from rag.vector_store import load_vector_store

    question = sys.argv[1] if len(sys.argv) > 1 else "Total Non-Current Assets as at March 31, 2025"
    store = load_vector_store()

    for mode in ("semantic", "hybrid"):
        print(f"\n{mode.upper()} top 5 for: {question!r}")
        for doc, score in retrieve(store, question, k=5, mode=mode):
            m = doc.metadata
            print(f"  score {score:.4f} | pages {m['page_start']}-{m['page_end']}")
