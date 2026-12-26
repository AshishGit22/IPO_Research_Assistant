"""
library.py — ONE job: manage the DRHP library on disk.

Every DRHP gets its own folder with its PDF, its own index, and a fingerprint:

    data/library/
    ├── active.txt                 the DRHP being researched right now
    ├── Jio DRHP/
    │   ├── Jio DRHP.pdf
    │   ├── fingerprint.txt        SHA-256 of the PDF's TEXT (spots duplicates)
    │   └── index/                 FAISS index of THIS DRHP only
    └── Meesho DRHP/ ...

One DRHP is researched at a time, so answers never mix companies.
Switching back to a DRHP only LOADS its saved index (seconds), no rebuild.

Test on its own:
    python -m rag.library            list the library
    python -m rag.library migrate    copy the old data/pdfs + data/index into the library
"""

import hashlib
import io
import logging
import re
import shutil
import sys
from pathlib import Path

from config import INDEX_DIR, LIBRARY_DIR, PDF_DIR
from pypdf import PdfReader

from rag.chunker import chunk_pages
from rag.load_pdf import load_pdf
from rag.vector_store import build_vector_store, load_vector_store, save_vector_store

ACTIVE_FILE = LIBRARY_DIR / "active.txt"

# Some PDFs make pypdf print thousands of harmless "Ignoring wrong pointing object"
# warnings while reading. Only show real errors.
logging.getLogger("pypdf").setLevel(logging.ERROR)


# --- Where things live -------------------------------------------------------

def drhp_dir(name):
    return LIBRARY_DIR / name


def pdf_path(name):
    return drhp_dir(name) / f"{name}.pdf"


def index_dir(name):
    return drhp_dir(name) / "index"


def list_drhps():
    """Names of the DRHPs that have a ready index, e.g. ["Jio DRHP", "Meesho DRHP"]."""
    if not LIBRARY_DIR.exists():
        return []
    return sorted(
        folder.name for folder in LIBRARY_DIR.iterdir()
        if (folder / "index" / "index.faiss").exists()
    )


# --- Duplicates: compare CONTENT, not names ---------------------------------

FINGERPRINT_VERSION = "text-v1:"  # marks fingerprints made from the PDF's text


def fingerprint(content):
    """SHA-256 of the PDF's TEXT (not its bytes).

    Why text: the same DRHP saved by a different program (e.g. opened and re-saved
    in Preview) has different BYTES but the same text. Hashing the bytes would
    miss that duplicate; hashing the text catches it.
    The same text always gives the same 64 characters; any change gives a different one.
    """
    reader = PdfReader(io.BytesIO(content))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    text = re.sub(r"\s+", " ", text).strip()  # ignore spacing differences
    return FINGERPRINT_VERSION + hashlib.sha256(text.encode("utf-8")).hexdigest()


def stored_fingerprint(name):
    """The saved fingerprint of a DRHP. Old (byte-based) ones are recomputed once."""
    fp_file = drhp_dir(name) / "fingerprint.txt"
    fp = fp_file.read_text().strip() if fp_file.exists() else ""
    if not fp.startswith(FINGERPRINT_VERSION):
        fp = fingerprint(pdf_path(name).read_bytes())
        fp_file.write_text(fp)
    return fp


def find_by_fingerprint(fp):
    """Name of the DRHP in the library with this fingerprint, or None."""
    for name in list_drhps():
        if stored_fingerprint(name) == fp:
            return name
    return None


# --- Adding and loading ------------------------------------------------------

def build_index_for(name):
    """Load this DRHP's PDF, chunk it, embed it, save its own index. Returns the store."""
    pages = load_pdf(pdf_path(name))
    store = build_vector_store(chunk_pages(pages))
    save_vector_store(store, folder=index_dir(name))
    return store


def add_drhp(filename, content):
    """Add a PDF to the library and build its index.

    Returns (name, already_in_library). If the SAME file is already there
    (under any name), nothing is rebuilt and its existing name is returned.
    """
    fp = fingerprint(content)
    existing = find_by_fingerprint(fp)
    if existing:
        return existing, True

    name = Path(filename).stem  # "Meesho DRHP.pdf" -> "Meesho DRHP"
    if drhp_dir(name).exists():
        raise ValueError(f"A different DRHP named '{name}' is already in the library.")

    drhp_dir(name).mkdir(parents=True)
    pdf_path(name).write_bytes(content)
    try:
        build_index_for(name)
    except Exception:
        shutil.rmtree(drhp_dir(name))  # don't leave a half-built entry behind
        raise
    # Written LAST: a DRHP only counts as "in the library" once its index is complete.
    (drhp_dir(name) / "fingerprint.txt").write_text(fp)
    return name, False


def load_active():
    """Load the ACTIVE DRHP's index (used by the test blocks of the rag/ files)."""
    name = get_active()
    if name is None:
        raise SystemExit("The DRHP library is empty. Add one: python build_index.py path/to/drhp.pdf")
    print(f"Using the active DRHP: {name}")
    return load_drhp(name)


def load_drhp(name):
    """Load one DRHP's saved index (a few seconds, no rebuild)."""
    if name not in list_drhps():
        raise ValueError(f"'{name}' is not in the library. Available: {list_drhps()}")
    return load_vector_store(folder=index_dir(name))


# --- Which DRHP is being researched ------------------------------------------

def get_active():
    """The active DRHP's name, or None. Falls back to the first one in the library."""
    if ACTIVE_FILE.exists():
        name = ACTIVE_FILE.read_text().strip()
        if name in list_drhps():
            return name
    drhps = list_drhps()
    return drhps[0] if drhps else None


def set_active(name):
    """Remember which DRHP is being researched (survives restarts)."""
    if name not in list_drhps():
        raise ValueError(f"'{name}' is not in the library.")
    ACTIVE_FILE.write_text(name)


# --- One-time move from the old layout ---------------------------------------

def migrate_old_layout():
    """COPY the old data/pdfs + data/index into the library (the old folders stay)."""
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    old_index_ok = (INDEX_DIR / "index.faiss").exists()
    for pdf in pdfs:
        content = pdf.read_bytes()
        if find_by_fingerprint(fingerprint(content)):
            print(f"  {pdf.name}: already in the library")
            continue
        name = pdf.stem
        drhp_dir(name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf, pdf_path(name))
        if len(pdfs) == 1 and old_index_ok:
            # The old index was built from exactly this one PDF: reuse it, no rebuild.
            shutil.copytree(INDEX_DIR, index_dir(name), dirs_exist_ok=True)
            print(f"  {pdf.name}: copied PDF + existing index")
        else:
            print(f"  {pdf.name}: copied PDF, building its index ...")
            build_index_for(name)
        (drhp_dir(name) / "fingerprint.txt").write_text(fingerprint(content))
    if get_active():
        set_active(get_active())


if __name__ == "__main__":
    if sys.argv[1:] == ["migrate"]:
        print(f"Copying old data into {LIBRARY_DIR} ...")
        migrate_old_layout()

    print(f"\nLibrary ({LIBRARY_DIR}):")
    for name in list_drhps():
        marker = "  <- active" if name == get_active() else ""
        print(f"  - {name}{marker}")
    if not list_drhps():
        print("  (empty)  Run:  python -m rag.library migrate")
