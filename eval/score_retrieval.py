"""
score_retrieval.py — scores ONLY the search step, no Gemini.

For each question in eval/questions.csv:
  - search ONCE for the top chunks
  - find the RANK of the first chunk that covers an expected page
    (rank 1 = the very first result; no such chunk = MISS)
not_found questions are skipped (they have no expected page).

hit@k = share of questions whose right chunk has rank <= k.
  hit@15 answers "did the right page reach Gemini at all?"
  hit@4  answers "was it near the TOP?" (a better search pushes it up)

Run from the project root:
    python -m eval.score_retrieval                 # uses SEARCH_MODE / USE_RERANKER from config.py
    python -m eval.score_retrieval hybrid          # try another mode without editing config
    python -m eval.score_retrieval hybrid rerank   # ... with the reranker on
"""

import csv
import sys
import time
from pathlib import Path

from config import EVAL_DRHP, SEARCH_MODE, TOP_K, USE_RERANKER
from rag.hybrid import retrieve
from rag.library import load_drhp

QUESTIONS_FILE = Path(__file__).parent / "questions.csv"

# The k values to report. TOP_K (what the app really uses) is always included.
K_VALUES = sorted({1, 4, 8, 15, TOP_K})


def load_questions(path=QUESTIONS_FILE):
    """Read the CSV into a list of dicts (one dict per row)."""
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_pages(text):
    """Turn "197;198" into {197, 198}. Empty text gives an empty set."""
    return {int(p) for p in text.split(";") if p.strip()}


def chunk_covers(metadata, expected_pages):
    """True if this chunk's page range includes any expected page."""
    start = metadata["page_start"]
    end = metadata["page_end"]
    return any(start <= page <= end for page in expected_pages)


def first_hit_rank(results, expected_pages):
    """Rank (1, 2, 3 ...) of the first result covering an expected page, or None."""
    for rank, (doc, _score) in enumerate(results, start=1):
        if chunk_covers(doc.metadata, expected_pages):
            return rank
    return None


def score_retrieval(store, questions, k_values=K_VALUES, mode=SEARCH_MODE, use_reranker=USE_RERANKER):
    """Search every question once. Return (ranks, misses).

    ranks:  {question id: rank or None}
    misses: details of questions with no hit within TOP_K, to study the failures
    """
    max_k = max(k_values)
    ranks = {}
    misses = []

    for q in questions:
        if q["type"] == "not_found":
            continue  # nothing to find, so nothing to score here

        expected = parse_pages(q["expected_pages"])
        results = retrieve(store, q["question"], k=max_k, mode=mode, use_reranker=use_reranker)
        rank = first_hit_rank(results, expected)
        ranks[q["id"]] = rank

        if rank is not None and rank <= TOP_K:
            print(f"  HIT   Q{q['id']:<3} rank {rank}")
        else:
            print(f"  MISS  Q{q['id']}")
            found_ranges = [
                (doc.metadata["page_start"], doc.metadata["page_end"])
                for doc, _score in results[:6]
            ]
            misses.append((q, expected, found_ranges))

    return ranks, misses


def hit_rate(ranks, k):
    """Share of questions whose right chunk is in the top k."""
    hits = sum(1 for rank in ranks.values() if rank is not None and rank <= k)
    return hits, len(ranks)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else SEARCH_MODE
    use_reranker = ("rerank" in sys.argv[2:]) if len(sys.argv) > 1 else USE_RERANKER
    questions = load_questions()
    print(f"Loaded {len(questions)} questions. Search mode: {mode}"
          f"{' + reranker' if use_reranker else ''}. Top {max(K_VALUES)} chunks ...\n")

    store = load_drhp(EVAL_DRHP)  # the questions are about this DRHP, whichever is active
    start_time = time.time()
    ranks, misses = score_retrieval(store, questions, mode=mode, use_reranker=use_reranker)
    seconds_per_question = (time.time() - start_time) / len(ranks)

    print("\nRetrieval hit rate:")
    for k in K_VALUES:
        hits, scored = hit_rate(ranks, k)
        marker = "   <- TOP_K used by the app" if k == TOP_K else ""
        print(f"  hit@{k:<3} {hits:>2}/{scored} = {hits / scored:.0%}{marker}")
    print(f"  search time: {seconds_per_question:.2f} s per question")

    if misses:
        print(f"\nMisses within top {TOP_K} (expected page vs. first 6 pages retrieved):")
        for q, expected, found_ranges in misses:
            print(f"\n  Q{q['id']}: {q['question']}")
            print(f"    expected: {sorted(expected)}")
            print(f"    got:      {found_ranges}")
