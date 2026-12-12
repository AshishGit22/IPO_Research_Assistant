"""
rag/chunker.py — ONE job: split PDF pages into smaller, overlapping chunks.

Input : list of page Documents (from load_pdf.py)
Output: list of chunk Documents, each with metadata:
        {"source": "Jio DRHP.pdf", "page_start": 50, "page_end": 51}

How it works ("join pages, then split"):
  1. For each PDF, join all its pages into ONE long text, and remember
     the character position where each page starts.
  2. Split the long text into chunks. Because the pages are joined,
     overlap also works across page breaks (no sentence is lost there).
  3. For each chunk, use its start and end positions to find which
     page(s) it came from. Most chunks are on one page; some span two.

Settings (CHUNK_SIZE, CHUNK_OVERLAP) live in config.py.

Test on its own:  python -m rag.chunker
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, PDF_DIR

# What we put between two pages when joining them. A line break means the
# splitter treats a page break like an ordinary line break.
PAGE_JOINER = "\n"


def find_page(position, page_starts):
    """Return the page number that contains this character position.

    page_starts is a list of (start_position, page_number), in order.
    The answer is the LAST page whose start is at or before `position`.
    """
    page = page_starts[0][1]
    for start, page_number in page_starts:
        if start <= position:
            page = page_number
        else:
            break  # list is in order, so no later page can match
    return page


def join_pages(pages):
    """Join page Documents (from ONE pdf) into one text.

    Returns (combined_text, page_starts), where page_starts is a list of
    (start_position, page_number) telling where each page begins.
    """
    parts = []
    page_starts = []
    position = 0
    for page in pages:
        page_starts.append((position, page.metadata["page"]))
        parts.append(page.page_content)
        position += len(page.page_content) + len(PAGE_JOINER)
    return PAGE_JOINER.join(parts), page_starts


def chunk_pages(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split page Documents into chunk Documents with page_start / page_end."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Where to try cutting, best first: paragraph, line, space, anywhere.
        separators=["\n\n", "\n", " ", ""],
        # Record where each chunk starts in the joined text (metadata "start_index").
        add_start_index=True,
    )

    # Group pages by PDF file, so a chunk never mixes two documents.
    pages_by_source = {}
    for page in pages:
        pages_by_source.setdefault(page.metadata["source"], []).append(page)

    all_chunks = []
    for source, source_pages in pages_by_source.items():
        combined_text, page_starts = join_pages(source_pages)
        pieces = splitter.split_documents([Document(page_content=combined_text)])

        for piece in pieces:
            start = piece.metadata["start_index"]
            end = start + len(piece.page_content) - 1  # position of the last character
            all_chunks.append(
                Document(
                    page_content=piece.page_content,
                    metadata={
                        "source": source,
                        "page_start": find_page(start, page_starts),
                        "page_end": find_page(end, page_starts),
                    },
                )
            )
    return all_chunks


# ---------------------------------------------------------------------------
# Quick self-test: python -m rag.chunker
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from rag.load_pdf import load_pdf

    # Show chunks from ONE fixed page, so when you change CHUNK_SIZE in
    # config.py you compare the same text each time. Change this number freely.
    SAMPLE_PAGE = 50

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {PDF_DIR}. Put a DRHP PDF there first.")
    else:
        pages = load_pdf(pdf_files[0])
        chunks = chunk_pages(pages)

        lengths = [len(c.page_content) for c in chunks]
        spanning = [c for c in chunks if c.metadata["page_start"] != c.metadata["page_end"]]
        print(f"Chunk size / overlap   : {CHUNK_SIZE} / {CHUNK_OVERLAP}")
        print(f"Pages                  : {len(pages)}")
        print(f"Chunks                 : {len(chunks)}")
        print(f"Average chunk length   : {sum(lengths) // len(lengths)} characters")
        print(f"Chunks spanning 2 pages: {len(spanning)}")

        # 1) A few chunks that START on the sample page.
        page_chunks = [c for c in chunks if c.metadata["page_start"] == SAMPLE_PAGE]
        print(f"\n{len(page_chunks)} chunks start on page {SAMPLE_PAGE}. First 3:")
        for i, chunk in enumerate(page_chunks[:3], start=1):
            print(f"\n===== Chunk {i} | {chunk.metadata} | {len(chunk.page_content)} chars =====")
            print(chunk.page_content)

        # 2) One chunk that crosses a page break, so you can see it working.
        if spanning:
            example = spanning[len(spanning) // 2]
            print(f"\n===== Example chunk spanning a page break | {example.metadata} =====")
            print(example.page_content)
