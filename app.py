"""
app.py — ENTRY POINT: chat with the DRHP in the browser (Streamlit).

v4: this app is now a CLIENT of the API. It does no RAG itself: it sends each
question to the FastAPI backend (api.py) over HTTP and shows what comes back.

Run (two terminals):
    1) uvicorn api:app          ← the backend (must be running first)
    2) streamlit run app.py     ← this page

Remember: Streamlit re-runs this WHOLE script on every click or Enter.
"""

import requests
import streamlit as st

from config import API_TIMEOUT, API_URL, LLM_MODEL

# Browser tab title and icon. Must be the first Streamlit command in the script.
st.set_page_config(page_title="IPO Research Assistant", page_icon="📄")


def check_api():
    """GET /health. Returns the JSON as a dict, or None if the API is not reachable."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.json()
    except requests.exceptions.RequestException:
        # ConnectionError, Timeout, ... all inherit from RequestException
        return None


def ask_api(question):
    """POST /ask. Returns (reply, sources), turning every failure into a friendly reply."""
    try:
        response = requests.post(
            f"{API_URL}/ask", json={"question": question}, timeout=API_TIMEOUT
        )
    except requests.exceptions.ConnectionError:
        return "The API is not running. Start it with `uvicorn api:app`.", []
    except requests.exceptions.Timeout:
        return f"No answer within {API_TIMEOUT} seconds. Please try again.", []

    # Use the status code from the API to decide what to show.
    if response.status_code == 200:
        result = response.json()
        return result["answer"], result["sources"]
    if response.status_code in (400, 503):
        # Our own errors from api.py: the message is in "detail".
        return f"⚠️ {response.json()['detail']}", []
    # Anything else (500 = a bug in the API): the details are in the API's terminal.
    return f"Sorry, the API had an error (status {response.status_code}).", []


def show_sources(sources):
    """Show the pages that search retrieved for one answer.

    sources is a list of dicts, e.g.
        [{"source": "Jio DRHP.pdf", "pages": "page 103", "score": 0.446}, ...]
    """
    # A closed box under the answer; the details show only when clicked.
    with st.expander("Sources"):
        for source in sources:
            # One line per retrieved chunk, e.g. "Jio DRHP.pdf | page 103 | score 0.446"
            st.write(f"{source['source']} | {source['pages']} | score {source['score']:.3f}")


st.title("IPO Research Assistant")

# Is the backend up? If not, say how to start it and stop drawing the page.
health = check_api()
if health is None:
    st.error(f"Cannot reach the API at {API_URL}. Start it with `uvicorn api:app`, then refresh.")
    st.stop()  # end this run: nothing below is drawn
if not health["index_loaded"]:
    st.error("The API has no index. Run `python build_index.py`, then restart the API.")
    st.stop()

st.caption(f"Connected to the API · {health['chunks']} chunks in the index")

# --- Sidebar: anything written with st.sidebar appears in the left panel ---
st.sidebar.header("About")
st.sidebar.write(f"API: {API_URL}")
st.sidebar.write(f"Chunks in index: {health['chunks']}")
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
    st.session_state.messages.append({'role': 'user', 'content': question})
    with st.chat_message('user'):
        st.write(question)

    with st.chat_message('assistant'):
        # The spinner shows "Thinking..." while the API works.
        with st.spinner('Thinking...'):
            reply, sources = ask_api(question)  # HTTP request instead of a Python import

        st.write(reply)
        if sources:
            show_sources(sources)

    # Save the answer AND its sources, so they are redrawn on the next re-run.
    st.session_state.messages.append({'role': 'assistant', 'content': reply, 'sources': sources})
