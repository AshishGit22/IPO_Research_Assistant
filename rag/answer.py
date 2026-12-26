"""
rag/answer.py — ONE job: answer a question using the found chunks + Gemini.

Steps inside answer_question():
    1. search for the chunks closest to the question (rag/hybrid.py: retrieve)
    2. format those chunks into a "Context" text with page labels
    3. fill the prompt template (rag/prompt.py) with context + question
    4. send the prompt to Gemini and return its answer + the sources used

Settings (LLM_MODEL, LLM_TEMPERATURE, TOP_K) live in config.py.
The API key is read from .env via config.py.

Test on its own:
    python -m rag.answer                       (asks a default question)
    python -m rag.answer "your own question"
"""

from langchain_google_genai import ChatGoogleGenerativeAI

from config import GOOGLE_API_KEY, LLM_MODEL, LLM_TEMPERATURE, TOP_K
from rag.prompt import PROMPT_TEMPLATE
from rag.hybrid import retrieve


def format_pages(metadata):
    """Turn chunk metadata into a readable page label: 'page 105' or 'pages 50-51'."""
    first, last = metadata["page_start"], metadata["page_end"]
    return f"page {first}" if first == last else f"pages {first}-{last}"


def format_context(results):
    """Turn search results into the Context text that goes into the prompt.

    Each chunk gets a label so Gemini knows where it came from, e.g.
        [Source 1 | Jio DRHP.pdf | page 105]
        ...chunk text...
    """
    blocks = []
    for number, (chunk, _score) in enumerate(results, start=1):
        label = f"[Source {number} | {chunk.metadata['source']} | {format_pages(chunk.metadata)}]"
        blocks.append(f"{label}\n{chunk.page_content}")
    return "\n\n".join(blocks)


def get_llm():
    """Create the Gemini chat model. Stops with a clear message if the key is missing."""
    if not GOOGLE_API_KEY:
        raise SystemExit("GOOGLE_API_KEY not found. Check your .env file (see .env.example).")
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        google_api_key=GOOGLE_API_KEY,
    )


def answer_question(question, store, k=TOP_K):
    """Answer one question. Returns a dict:
        {"answer": "...text...",
         "sources": [{"source": "Jio DRHP.pdf", "pages": "page 105", "score": 0.40}, ...]}
    """
    # 1. Retrieve: find the chunks closest in meaning to the question.
    results = retrieve(store, question, k=k)  # follows SEARCH_MODE in config.py

    # 2 + 3. Build the prompt: fill the {context} and {question} blanks.
    prompt = PROMPT_TEMPLATE.format(context=format_context(results), question=question)

    # 4. Generate: send the prompt to Gemini.
    response = get_llm().invoke(prompt)

    sources = [
        {
            "source": chunk.metadata["source"],
            "pages": format_pages(chunk.metadata),
            "score": float(score),
        }
        for chunk, score in results
    ]
    return {"answer": response.text, "sources": sources}


# ---------------------------------------------------------------------------
# Quick self-test: python -m rag.answer ["optional question"]
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    from rag.vector_store import load_vector_store

    question = " ".join(sys.argv[1:]) or "What is the promoter shareholding before the offer?"

    store = load_vector_store()  # run build_index.py first if this fails
    result = answer_question(question, store)

    print(f"Question: {question}\n")
    print(result["answer"])
    print("\nRetrieved chunks (lower score = closer):")
    for source in result["sources"]:
        print(f"  - {source['source']} | {source['pages']} | score {source['score']:.3f}")
