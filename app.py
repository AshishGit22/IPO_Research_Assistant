"""
app.py — ENTRY POINT: chat with the DRHP in the browser (Streamlit).

Run (after python build_index.py):
    streamlit run app.py

Remember: Streamlit re-runs this WHOLE script on every click or Enter.
Like ask.py, this file contains no RAG logic: it only calls the rag/ engine.
"""

import time

import streamlit as st

from config import INDEX_DIR
from rag.vector_store import load_vector_store

# Browser tab title and icon. Must be the first Streamlit command in the script.
st.set_page_config(page_title="IPO Research Assistant", page_icon="📄")


# @st.cache_resource = run this function ONCE, then reuse the result on every
# re-run (and for every user), instead of reloading the model + index each time.
@st.cache_resource(show_spinner="Loading the search index (first time only) ...")
def get_store():
    return load_vector_store()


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



if 'messages' not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.write(msg['content'])

question = st.chat_input('Ask a question about IPO..')

if question:
    st.session_state.messages.append({'role':'user','content':question})
    with st.chat_message('user'):
        st.write(question)

    reply = f'you said : {question}'

    st.session_state.messages.append({'role':'assistant','content':reply})
    with st.chat_message('assistant'):
        st.write(reply)