"""
rag/load_pdf.py — ONE job: read PDF files into pages, keeping page numbers.

Input : a PDF file (or the folder of PDFs)
Output: a list of LangChain Documents, one per page:
        Document(page_content="text of the page",
                 metadata={"source": "Jio DRHP.pdf", "page": 12})

Page numbers are the PDF page numbers (what your PDF viewer shows),
counted from 1, NOT the number printed at the bottom of the DRHP page.

Test on its own:  python -m rag.load_pdf
"""

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from config import LIBRARY_DIR, PDF_DIR


def load_pdf(pdf_path):
    """Read one PDF and return a list of Documents, one per page that has text."""
    pdf_path = Path(pdf_path)
    reader = PdfReader(pdf_path)

    pages = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""  # extract_text() can return None

        # Skip pages with no text (blank pages, or pages that are only an image).
        if not text.strip():
            continue

        pages.append(
            Document(
                page_content=text,
                metadata={
                    "source": pdf_path.name,  # file name, e.g. "Jio DRHP.pdf"
                    "page": index + 1,        # pypdf counts from 0, humans from 1
                },
            )
        )
    return pages


def load_all_pdfs(folder=PDF_DIR):
    """Read every PDF in a folder. Returns one combined list of page Documents."""
    all_pages = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        all_pages.extend(load_pdf(pdf_path))
    return all_pages


# ---------------------------------------------------------------------------
# Quick self-test: python -m rag.load_pdf
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pdf_files = sorted(LIBRARY_DIR.glob("*/*.pdf"))  # the PDFs in the DRHP library
    if not pdf_files:
        print(f"No PDFs found in {LIBRARY_DIR}. Add one: python build_index.py path/to/drhp.pdf")
    else:
        first_pdf = pdf_files[0]
        total_pages = len(PdfReader(first_pdf).pages)
        pages = load_pdf(first_pdf)

        print(f"File            : {first_pdf.name}")
        print(f"Pages in PDF    : {total_pages}")
        print(f"Pages with text : {len(pages)}")
        print(f"Skipped (empty) : {total_pages - len(pages)}")

        first = pages[0]
        print("\n--- First page with text ---")
        print("Metadata:", first.metadata)
        print(first.page_content[:1500])  # first 1500 characters only
