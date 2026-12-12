"""
rag/vector_store.py — ONE job: turn chunks into embeddings and search them.

Four functions:
    build_vector_store(chunks)  chunks -> embeddings -> FAISS index (in memory)
    save_vector_store(store)    write the index to data/index/
    load_vector_store()         read the index back from data/index/
    search(store, question)     find the chunks closest in meaning to a question

Settings (EMBEDDING_MODEL, INDEX_DIR, TOP_K) live in config.py.

Test on its own:
    python -m rag.vector_store                       (searches "promoter shareholding")
    python -m rag.vector_store "your own question"
"""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL, INDEX_DIR, TOP_K


def get_embedding_model():
    """Load the local embedding model (downloads it the first time, ~130 MB)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        # Scale every vector to length 1, so distances compare meaning fairly.
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(chunks):
    """Embed every chunk and put the vectors into a new FAISS index."""
    embedding_model = get_embedding_model()
    # This line does the heavy work: it embeds all chunks (can take a few minutes).
    return FAISS.from_documents(chunks, embedding_model)


def save_vector_store(store, folder=INDEX_DIR):
    """Save the index to disk (creates index.faiss and index.pkl in the folder)."""
    store.save_local(str(folder))


def load_vector_store(folder=INDEX_DIR):
    """Load a saved index from disk. The same embedding model must be used."""
    embedding_model = get_embedding_model()
    # index.pkl is a "pickle" file, and loading a pickle can run code hidden
    # inside it. That is only safe for files WE created, so LangChain makes us
    # confirm it here. Never load an index someone else sent you.
    return FAISS.load_local(
        str(folder),
        embedding_model,
        allow_dangerous_deserialization=True,
    )


def search(store, question, k=TOP_K):
    """Return the k closest chunks as a list of (Document, score).

    Score = distance between the question and the chunk: LOWER means MORE similar.
    """
    return store.similarity_search_with_score(question, k=k)


# ---------------------------------------------------------------------------
# Quick self-test: python -m rag.vector_store ["optional question"]
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import time

    from config import PDF_DIR
    from rag.chunker import chunk_pages
    from rag.load_pdf import load_pdf

    # sys.argv is the list of words typed after the command.
    # If you typed a question, use it; otherwise use a default one.
    question = " ".join(sys.argv[1:]) or "promoter shareholding"

    if (INDEX_DIR / "index.faiss").exists():
        print(f"Loading saved index from {INDEX_DIR} ...")
        store = load_vector_store()
    else:
        pdf_files = sorted(PDF_DIR.glob("*.pdf"))
        if not pdf_files:
            sys.exit(f"No PDFs found in {PDF_DIR}. Put a DRHP PDF there first.")
        print("No saved index yet: building one (first time takes a few minutes) ...")
        start_time = time.time()
        chunks = chunk_pages(load_pdf(pdf_files[0]))
        store = build_vector_store(chunks)
        save_vector_store(store)
        print(f"Built and saved {len(chunks)} chunks in {time.time() - start_time:.0f} seconds.")

    print(f'\nQuestion: "{question}"')
    for rank, (chunk, score) in enumerate(search(store, question, k=3), start=1):
        first, last = chunk.metadata["page_start"], chunk.metadata["page_end"]
        pages = f"page {first}" if first == last else f"pages {first}-{last}"
        print(f"\n===== #{rank} | {pages} | score {score:.3f} (lower = closer) =====")
        print(chunk.page_content[:600])  # first 600 characters only
