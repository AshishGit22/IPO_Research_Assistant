"""
score_retrieval.py — scores ONLY the search step (FAISS), no Gemini.

For each question in eval/questions.csv:
  - run the search and get the top K chunks
  - HIT  if any chunk covers at least one expected page
  - MISS otherwise
not_found questions are skipped (they have no expected page).

Hit rate = hits / questions scored.

Run from the project root:
    python -m eval.score_retrieval
"""

import csv
from pathlib import Path

from config import TOP_K
from rag.vector_store import load_vector_store, search

QUESTIONS_FILE = Path(__file__).parent / "questions.csv"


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


def score_retrieval(store, questions, k=TOP_K):
    """Search every question and return (hits, scored, misses)."""
    hits = 0
    scored = 0
    misses = []  # keep details so we can study the failures

    for q in questions:
        if q["type"] == "not_found":
            continue  # nothing to find, so nothing to score here

        expected = parse_pages(q["expected_pages"])
        results = search(store, q["question"], k=k)
        found_ranges = [
            (doc.metadata["page_start"], doc.metadata["page_end"])
            for doc, _score in results
        ]

        scored += 1
        if any(chunk_covers(doc.metadata, expected) for doc, _score in results):
            hits += 1
            print(f"  HIT   Q{q['id']}")
        else:
            print(f"  MISS  Q{q['id']}")
            misses.append((q, expected, found_ranges))

    return hits, scored, misses


if __name__ == "__main__":
    questions = load_questions()
    print(f"Loaded {len(questions)} questions. Searching top {TOP_K} chunks ...\n")

    store = load_vector_store()
    hits, scored, misses = score_retrieval(store, questions)

    print(f"\nRetrieval hit rate: {hits}/{scored} = {hits / scored:.0%}")

    if misses:
        print("\nMisses (expected page vs. pages actually retrieved):")
        for q, expected, found_ranges in misses:
            print(f"\n  Q{q['id']}: {q['question']}")
            print(f"    expected: {sorted(expected)}")
            print(f"    got:      {found_ranges}")
