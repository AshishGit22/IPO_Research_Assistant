"""
app.py — ENTRY POINT: chat with the DRHP in the browser (Streamlit).

Run (after python build_index.py):
    streamlit run app.py

Remember: Streamlit re-runs this WHOLE script on every click or Enter.
Like ask.py, this file contains no RAG logic: it only calls the rag/ engine.
"""

import time

import streamlit as st

from config import INDEX_DIR, LLM_MODEL
from rag.answer import answer_question
from rag.vector_store import load_vector_store

# Browser tab title and icon. Must be the first Streamlit command in the script.
st.set_page_config(page_title="IPO Research Assistant", page_icon="📄")


# @st.cache_resource = run this function ONCE, then reuse the result on every
# re-run (and for every user), instead of reloading the model + index each time.
@st.cache_resource(show_spinner="Loading the search index (first time only) ...")
def get_store():
    return load_vector_store()


def show_sources(sources):
    """Show the pages that search retrieved for one answer.

    sources is a list of dicts, e.g.
        [{"source": "Jio DRHP.pdf", "pages": "page 103", "score": 0.446}, ...]

    ✋ YOUR PART (Step 5): redesign how this looks. This plain version is a start.
    """
    # A closed box under the answer; the details show only when clicked.
    with st.expander("Sources"):
        for source in sources:
            # One line per retrieved chunk, e.g. "Jio DRHP.pdf | page 103 | score 0.446"
            st.write(f"{source['source']} | {source['pages']} | score {source['score']:.3f}")


st.title("IPO Research Assistant")

# No index yet? Show a friendly message and stop the script here.
if not (INDEX_DIR / "index.faiss").exists():
    st.error("No index found. Run `python build_index.py` first, then refresh this page.")
    st.stop()  # end this run: nothing below is drawn

start_time = time.time()
store = get_store()
load_seconds = time.time() - start_time

# st.caption = small grey text. store.index.ntotal = number of vectors (chunks) in FAISS.
st.caption(f"Index ready: {store.index.ntotal} chunks · loaded in {load_seconds:.2f} seconds")

# --- Sidebar: anything written with st.sidebar appears in the left panel ---
st.sidebar.header("About")
st.sidebar.write(f"Chunks in index: {store.index.ntotal}")
st.sidebar.write(f"LLM model: {LLM_MODEL}")

if 'messages' not in st.session_state:
    st.session_state.messages = []

# Clear chat: on the run right after the click, empty the history.
# This must come BEFORE the loop below, so the empty list is what gets drawn.
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.write(msg['content'])
        # Old user messages have no "sources" key, so .get() returns None for them.
        if msg.get('sources'):
            show_sources(msg['sources'])

question = st.chat_input('Ask a question about IPO..')

if question:
    st.session_state.messages.append({'role':'user','content':question})
    with st.chat_message('user'):
        st.write(question)

    with st.chat_message('assistant'):
        try:
            # The spinner shows "Thinking..." while the code inside runs.
            with st.spinner('Thinking...'):
                result = answer_question(question, store)  # the same engine ask.py uses
            reply = result['answer']
            sources = result['sources']
        except Exception as error:  # e.g. network problem or Gemini rate limit
            reply = f'Sorry, something went wrong: {error}'
            sources = []

        st.write(reply)
        if sources:
            show_sources(sources)

    # Save the answer AND its sources, so they are redrawn on the next re-run.
    st.session_state.messages.append({'role': 'assistant', 'content': reply, 'sources': sources})