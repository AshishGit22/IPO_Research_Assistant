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

from config import API_TIMEOUT, API_URL, INGEST_TIMEOUT, LLM_MODEL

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


def get_library():
    """GET /drhps -> {"drhps": [...names...], "active": name or None}."""
    return requests.get(f"{API_URL}/drhps", timeout=10).json()


def select_drhp(name):
    """POST /drhps/select: switch the API to another DRHP (loads its saved index)."""
    requests.post(f"{API_URL}/drhps/select", json={"name": name}, timeout=API_TIMEOUT)


def upload_drhp(uploaded_file):
    """POST /ingest with the PDF. Returns (ok, message)."""
    try:
        response = requests.post(
            f"{API_URL}/ingest",
            # (file name, file bytes, file type): sent as a multipart upload, like a web form
            files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
            timeout=INGEST_TIMEOUT,
        )
    except requests.exceptions.RequestException as error:
        return False, f"Upload failed: {type(error).__name__}"
    if response.status_code == 200:
        return True, response.json()["message"]
    return False, f"⚠️ {response.json().get('detail', response.status_code)}"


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

if 'messages' not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: anything written with st.sidebar appears in the left panel ---
st.sidebar.header("Your DRHPs")
library = get_library()

# 1) Pick which DRHP to research. Switching loads its saved index (seconds).
if library["drhps"]:
    choice = st.sidebar.selectbox(
        "Researching", library["drhps"], index=library["drhps"].index(library["active"])
    )
    if choice != library["active"]:
        with st.spinner(f"Loading {choice} ..."):
            select_drhp(choice)
        st.session_state.messages = []  # the old chat was about another DRHP
        st.rerun()  # start the script again, now with the new DRHP active

# 2) Add a new DRHP. Its index is built once (1-2 minutes), then it is in the library.
uploaded = st.sidebar.file_uploader("Add a DRHP (PDF)", type="pdf")
if uploaded is not None and st.sidebar.button("Add to library"):
    with st.spinner(f"Reading and indexing {uploaded.name} (1-2 minutes) ..."):
        ok, message = upload_drhp(uploaded)
    if ok:
        st.session_state.messages = []
        st.session_state.flash = message  # show it after the rerun below
        st.rerun()
    st.sidebar.error(message)

if "flash" in st.session_state:
    st.sidebar.success(st.session_state.pop("flash"))  # pop = show once, then forget

st.sidebar.divider()
st.sidebar.header("About")
st.sidebar.write(f"API: {API_URL}")
st.sidebar.write(f"LLM model: {LLM_MODEL}")

# No DRHP yet? Everything below needs one.
if not health["index_loaded"]:
    st.info("Your library is empty. Add a DRHP PDF in the sidebar to start.")
    st.stop()

st.caption(f"Researching **{health['active']}** · {health['chunks']} chunks")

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
