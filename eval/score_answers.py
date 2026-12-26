"""
score_answers.py — scores the FULL pipeline (search + Gemini).

For each question it asks Gemini and checks the answer with simple rules:
  number    -> PASS if the answer contains the expected number
  text      -> PASS if the answer contains EVERY key term (split on ";")
  not_found -> PASS if the answer contains "could not find"
Checks ignore capital letters, and commas are removed before comparing,
so "5656869" still matches "5,656,869".

It also shows the retrieval result (HIT/MISS) next to each answer, so we
can tell a retrieval problem from a generation problem.

Gemini free tier has rate limits, so by default we only run a few
questions of each type (QUESTIONS_PER_TYPE) and pause between calls.

Run from the project root:
    python -m eval.score_answers
"""

import time

from config import EVAL_DRHP, TOP_K
from eval.score_retrieval import chunk_covers, load_questions, parse_pages
from rag.answer import answer_question
from rag.hybrid import retrieve
from rag.library import load_drhp

QUESTIONS_PER_TYPE = 2   # 2 number + 2 text + 2 not_found = 6 Gemini calls. None = all.
PAUSE_SECONDS = 5        # wait between Gemini calls (free tier rate limit)
NOT_FOUND_PHRASE = "could not find"


def normalise(text):
    """Lowercase and remove commas, so number formats compare fairly."""
    return text.lower().replace(",", "")


def pick_questions(questions, per_type=QUESTIONS_PER_TYPE):
    """Keep only the first `per_type` questions of each type."""
    if per_type is None:
        return questions
    picked = []
    counts = {}
    for q in questions:
        counts[q["type"]] = counts.get(q["type"], 0) + 1
        if counts[q["type"]] <= per_type:
            picked.append(q)
    return picked


def check_answer(answer, question):
    """Return (passed, missing_terms) for one answer."""
    answer_norm = normalise(answer)

    if question["type"] == "not_found":
        passed = NOT_FOUND_PHRASE in answer_norm
        return passed, [] if passed else [NOT_FOUND_PHRASE]

    terms = [t.strip() for t in question["expected_answer"].split(";") if t.strip()]
    missing = [t for t in terms if normalise(t) not in answer_norm]
    return len(missing) == 0, missing


def retrieval_result(store, question):
    """HIT / MISS for this question, or '-' for not_found (no page to find)."""
    if question["type"] == "not_found":
        return "-"
    expected = parse_pages(question["expected_pages"])
    results = retrieve(store, question["question"], k=TOP_K)
    hit = any(chunk_covers(doc.metadata, expected) for doc, _score in results)
    return "HIT" if hit else "MISS"


if __name__ == "__main__":
    questions = pick_questions(load_questions())
    print(f"Scoring {len(questions)} questions (Gemini calls: {len(questions)}) ...\n")

    store = load_drhp(EVAL_DRHP)  # the questions are about this DRHP, whichever is active
    passes = 0
    failures = []

    for i, q in enumerate(questions):
        if i > 0:
            time.sleep(PAUSE_SECONDS)

        retrieval = retrieval_result(store, q)
        try:
            answer = answer_question(q["question"], store)["answer"]
        except Exception as error:
            answer = f"ERROR: {error}"

        passed, missing = check_answer(answer, q)
        if passed:
            passes += 1
        else:
            failures.append((q, answer, missing))

        verdict = "PASS" if passed else "FAIL"
        print(f"  {verdict}  Q{q['id']:<3} {q['type']:<10} retrieval: {retrieval}")

    print(f"\nAnswer score: {passes}/{len(questions)} = {passes / len(questions):.0%}")

    if failures:
        print("\nFailures (check these by hand):")
        for q, answer, missing in failures:
            print(f"\n  Q{q['id']}: {q['question']}")
            print(f"    missing: {missing}")
            print(f"    answer:  {answer[:400]}")
