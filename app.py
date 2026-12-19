import streamlit as st

st.title('This is STreamlit Demo !!')

question = st.text_input('ask any question')

if question:
    st.write('The question asked was: ', question)

if "count" not in st.session_state:
    st.session_state.count = 0

if st.button('Click me'):
    st.session_state.count += 1
st.write ('show count: ', st.session_state.count)