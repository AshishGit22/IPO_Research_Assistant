"""
ask.py — ENTRY POINT: chat with the DRHP in the terminal.

Run:
    python ask.py      (chats with the ACTIVE DRHP in the library, see rag/library.py)

Type a question and press Enter. Type "exit" (or press Ctrl+C) to quit.

Like build_index.py, this file contains no RAG logic of its own.
It loads the index ONCE, then calls answer_question() for every question.
"""

from rag.answer import answer_question
from rag.library import get_active, load_drhp

EXIT_WORDS = {"exit", "quit", "q"}


def print_result(result):
    """Print the answer, then the pages that search retrieved."""
    print(f"\nBot: {result['answer']}")
    print("\nRetrieved chunks (lower score = closer):")
    for source in result["sources"]:
        print(f"  - {source['source']} | {source['pages']} | score {source['score']:.3f}")
    print("-" * 60)


def main():
    name = get_active()
    if name is None:
        raise SystemExit("The DRHP library is empty. Run  python -m rag.library migrate  first.")

    print(f"Loading {name} (one time) ...")
    store = load_drhp(name)
    print(f'Ready! Ask a question about {name}. Type "exit" to quit.\n')

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):  # Ctrl+C or Ctrl+D
            print()
            break

        if not question:            # empty line: just ask again
            continue
        if question.lower() in EXIT_WORDS:
            break

        try:
            result = answer_question(question, store)
            print_result(result)
        except KeyboardInterrupt:   # Ctrl+C while waiting for Gemini
            print("\n(Cancelled. Ask another question, or type exit.)")
        except Exception as error:  # e.g. network problem: report it, keep chatting
            print(f"\nSomething went wrong: {error}\nTry again or ask another question.")

    print("Goodbye!")


if __name__ == "__main__":
    main()
