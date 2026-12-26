"""
keyword_search.py — ONE job: keyword search (BM25) over the same chunks as FAISS.

BM25 scores a chunk by how many of the question's words it contains, giving
more weight to RARE words ("non-current", "ARPU") than common ones ("the", "of").
No embeddings, no meaning: just exact words. Fast, free, runs locally.

We don't save a separate keyword index: it is built in memory (about a second)
from the chunks that are already stored inside the FAISS index.

Test on its own:
    python -m rag.keyword_search "Total Non-Current Assets"
"""

import re
import sys

from rank_bm25 import BM25Okapi

# Small, very common words that carry no meaning for search.
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from", "how",
    "in", "is", "it", "its", "of", "on", "or", "s", "the", "to", "was", "were", "what",
    "which", "who", "why", "with",  # "s" = left over from "Jio's"
}


def tokenize(text):
    """Split text into lowercase words and numbers.

    "Total Assets of ₹5,656,869 million" -> ["total", "assets", "5656869", "million"]
    Commas inside numbers are removed first, so "5,656,869" stays one token.
    """
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)
    return [w for w in words if w not in STOP_WORDS]


def all_chunks(store):
    """Every chunk (Document) stored in the FAISS index, in index order."""
    ids = [store.index_to_docstore_id[i] for i in range(store.index.ntotal)]
    return [store.docstore.search(doc_id) for doc_id in ids]


class KeywordIndex:
    """A BM25 index over a list of chunks."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])

    def search(self, question, k):
        """Return the top k chunks as [(Document, bm25_score), ...], best first.

        Higher score = better match (the OPPOSITE of FAISS distance).
        """
        scores = self.bm25.get_scores(tokenize(question))
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]


def build_keyword_index(store):
    """Build the BM25 index from the chunks inside a FAISS store."""
    return KeywordIndex(all_chunks(store))


if __name__ == "__main__":
    from rag.vector_store import load_vector_store

    question = sys.argv[1] if len(sys.argv) > 1 else "Total Non-Current Assets"
    print(f"Tokens: {tokenize(question)}\n")

    keyword_index = build_keyword_index(load_vector_store())
    print(f"Keyword index over {len(keyword_index.chunks)} chunks. Top 5 for: {question!r}\n")
    for doc, score in keyword_index.search(question, k=5):
        m = doc.metadata
        print(f"  score {score:6.2f} | pages {m['page_start']}-{m['page_end']} | {doc.page_content[:80]!r}")
