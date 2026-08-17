"""
app.py - Streamlit front end for the YouTube RAG Chatbot.

Run with: streamlit run app.py
"""

import streamlit as st

from rag_engine import (
    RAGError,
    build_chain,
    build_vectorstore,
    extract_video_id,
    fetch_transcript_chunks,
    get_sources_for_question,
)

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎬")
st.title("🎬 YouTube RAG Chatbot")
st.caption(
    "Paste a YouTube link, index its transcript, then ask questions. "
    "Every answer cites the timestamp it came from."
)

# --- Session state -----------------------------------------------------
if "chain" not in st.session_state:
    st.session_state.chain = None
    st.session_state.retriever = None
    st.session_state.video_id = None
    st.session_state.messages = []

# --- Indexing form -------------------------------------------------------
with st.form("index_form"):
    url_input = st.text_input("YouTube URL or video ID")
    submitted = st.form_submit_button("Index this video")

if submitted:
    try:
        with st.spinner("Fetching transcript..."):
            video_id = extract_video_id(url_input)
            chunks = fetch_transcript_chunks(video_id)
        with st.spinner(f"Embedding {len(chunks)} chunks..."):
            vectorstore = build_vectorstore(chunks)
            chain, retriever = build_chain(vectorstore)

        st.session_state.chain = chain
        st.session_state.retriever = retriever
        st.session_state.video_id = video_id
        st.session_state.messages = []
        st.success(f"Indexed {len(chunks)} chunks. Ask away below.")
    except RAGError as e:
        st.error(str(e))

# --- Chat interface --------------------------------------------------
if st.session_state.chain:
    st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask something about this video...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = st.session_state.chain.invoke(question)
                    sources = get_sources_for_question(
                        st.session_state.retriever, question
                    )
                except Exception as e:  # noqa: BLE001 - show any runtime failure cleanly
                    answer = f"Something went wrong answering that: {e}"
                    sources = []

            st.markdown(answer)

            if sources:
                with st.expander("Sources used"):
                    for doc in sources:
                        ts = int(doc.metadata.get("start_seconds", 0))
                        video_link = (
                            f"https://www.youtube.com/watch?v="
                            f"{st.session_state.video_id}&t={ts}s"
                        )
                        st.markdown(f"**[{ts}s]({video_link})** — {doc.page_content[:200]}...")

        st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("Index a video above to start chatting.")
