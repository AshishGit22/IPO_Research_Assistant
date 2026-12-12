"""
build_index.py — ENTRY POINT: build the search index from all PDFs.

Run this once, and again whenever you add a PDF or change chunk settings:
    python build_index.py

What it does (each step is a function from the rag/ package):
    1. load_all_pdfs()       read every PDF in data/pdfs/, page by page
    2. chunk_pages()         split the pages into overlapping chunks
    3. build_vector_store()  embed the chunks into a FAISS index
    4. save_vector_store()   save the index to data/index/

This file contains no RAG logic of its own. It only calls the engine in order.
"""

import sys
import time

from config import CHUNK_OVERLAP, CHUNK_SIZE, INDEX_DIR, PDF_DIR
from rag.chunker import chunk_pages
from rag.load_pdf import load_all_pdfs
from rag.vector_store import build_vector_store, save_vector_store


def main():
    start_time = time.time()

    # 1. Load
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        sys.exit(f"No PDFs found in {PDF_DIR}. Put at least one DRHP PDF there.")
    print(f"[1/4] Loading {len(pdf_files)} PDF(s) from {PDF_DIR} ...")
    for pdf_path in pdf_files:
        print(f"      - {pdf_path.name}")
    pages = load_all_pdfs(PDF_DIR)
    print(f"      {len(pages)} pages with text")

    # 2. Chunk
    print(f"[2/4] Chunking (size {CHUNK_SIZE}, overlap {CHUNK_OVERLAP}) ...")
    chunks = chunk_pages(pages)
    print(f"      {len(chunks)} chunks")

    # 3. Embed (the slow step)
    print("[3/4] Embedding chunks (the slow part, about a minute per DRHP) ...")
    store = build_vector_store(chunks)

    # 4. Save
    print(f"[4/4] Saving index to {INDEX_DIR} ...")
    save_vector_store(store)

    print(f"\nDone in {time.time() - start_time:.0f} seconds.")
    print('Test it with:  python -m rag.vector_store "your question"')


# Only run main() when this file is run directly (not when imported).
if __name__ == "__main__":
    main()
