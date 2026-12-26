"""
build_index.py — ENTRY POINT: add DRHPs to the library, or rebuild their indexes.

    python build_index.py path/to/Meesho DRHP.pdf   add a new DRHP (builds its index, ~1-2 min)
    python build_index.py                            rebuild the index of EVERY DRHP in the library
                                                     (needed after changing chunk settings in config.py)

Each DRHP has its own folder and index in data/library/ (see rag/library.py).
This file contains no RAG logic of its own. It only calls the engine.
"""

import sys
import time
from pathlib import Path

from config import CHUNK_OVERLAP, CHUNK_SIZE, LIBRARY_DIR
from rag.library import add_drhp, build_index_for, list_drhps, set_active


def add_new(pdf_file):
    """Add one PDF to the library and make it the active DRHP."""
    pdf_file = Path(pdf_file)
    if not pdf_file.exists():
        sys.exit(f"File not found: {pdf_file}")
    print(f"Adding {pdf_file.name} (chunk size {CHUNK_SIZE}, overlap {CHUNK_OVERLAP}) ...")
    name, already = add_drhp(pdf_file.name, pdf_file.read_bytes())
    set_active(name)
    if already:
        print(f"{name} is already in the library (same text): nothing rebuilt. Selected it.")
    else:
        print(f"Added {name} to the library and selected it.")


def rebuild_all():
    """Rebuild every DRHP's index from its PDF (e.g. after changing CHUNK_SIZE)."""
    names = list_drhps()
    if not names:
        sys.exit(f"The library ({LIBRARY_DIR}) is empty. Add one: python build_index.py path/to/drhp.pdf")
    for name in names:
        print(f"Rebuilding {name} (chunk size {CHUNK_SIZE}, overlap {CHUNK_OVERLAP}) ...")
        store = build_index_for(name)
        print(f"      {store.index.ntotal} chunks")


if __name__ == "__main__":
    start_time = time.time()
    if len(sys.argv) > 1:
        add_new(" ".join(sys.argv[1:]))  # join: allows spaces in the file name without quotes
    else:
        rebuild_all()
    print(f"\nDone in {time.time() - start_time:.0f} seconds.")
