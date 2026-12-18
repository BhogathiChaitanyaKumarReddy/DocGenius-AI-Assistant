"""
app.py
------
Streamlit front-end for the enhanced RAG chatbot.

Task 1 (runtime KB updates): a file uploader in the sidebar accepts PDF/CSV
files at any point in the session. Each new file is loaded, chunked, embedded,
and merged into the live FAISS index via rag_engine.build_or_update_vectorstore,
so the chatbot can answer from it immediately -- no restart required.

Task 2 (chat history): st.session_state holds both the display transcript
and the LangChain ConversationBufferMemory, so every answer is generated
with the full prior conversation as context. A "New Session" button is the
only thing that resets it.
"""

import os
import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    process_uploaded_file,
    build_or_update_vectorstore,
    build_conversational_chain,
)
from langchain.memory import ConversationBufferMemory

load_dotenv()

st.set_page_config(page_title="RAG Chatbot — Enhanced", page_icon="💬", layout="wide")


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

def init_session_state():
    defaults = {
        "vectorstore": None,          # FAISS index, grows as files are uploaded
        "chain": None,                # ConversationalRetrievalChain (rebuilt when KB changes)
        "memory": None,                # ConversationBufferMemory -- persists across reruns
        "messages": [],                # transcript shown in the UI
        "indexed_files": [],           # names of files already merged into the KB
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def start_new_session():
    """Task 2 requirement: conversation resets ONLY when the user asks for it."""
    st.session_state.messages = []
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True, output_key="answer"
    )
    if st.session_state.vectorstore is not None:
        st.session_state.chain = build_conversational_chain(
            st.session_state.vectorstore, get_api_key(), st.session_state.memory
        )


def get_api_key() -> str:
    return st.session_state.get("api_key") or os.getenv("GOOGLE_API_KEY", "")


init_session_state()

# ---------------------------------------------------------------------------
# Sidebar: API key + document upload (Task 1)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Setup")
    api_key_input = st.text_input(
        "Google API Key",
        type="password",
        value=os.getenv("GOOGLE_API_KEY", ""),
        help="Needed for embeddings + Gemini. Stored only in this session.",
    )
    if api_key_input:
        st.session_state.api_key = api_key_input

    st.divider()
    st.header("📄 Knowledge Base")
    st.caption("Upload PDFs or CSVs any time — the chatbot updates instantly.")

    uploaded_files = st.file_uploader(
        "Add documents",
        type=["pdf", "csv"],
        accept_multiple_files=True,
    )

    if uploaded_files and get_api_key():
        new_files = [f for f in uploaded_files if f.name not in st.session_state.indexed_files]
        if new_files:
            with st.spinner(f"Processing {len(new_files)} new file(s)..."):
                all_new_docs = []
                for f in new_files:
                    try:
                        chunks = process_uploaded_file(f, get_api_key())
                        all_new_docs.extend(chunks)
                        st.session_state.indexed_files.append(f.name)
                    except Exception as e:
                        st.error(f"Failed to process {f.name}: {e}")

                if all_new_docs:
                    st.session_state.vectorstore = build_or_update_vectorstore(
                        all_new_docs,
                        get_api_key(),
                        existing_store=st.session_state.vectorstore,
                    )
                    # Rebuild the chain on the updated store, but reuse the
                    # SAME memory object so chat history is not lost.
                    if st.session_state.memory is None:
                        st.session_state.memory = ConversationBufferMemory(
                            memory_key="chat_history",
                            return_messages=True,
                            output_key="answer",
                        )
                    st.session_state.chain = build_conversational_chain(
                        st.session_state.vectorstore,
                        get_api_key(),
                        st.session_state.memory,
                    )
            st.success(f"Knowledge base updated with: {', '.join(f.name for f in new_files)}")

    if st.session_state.indexed_files:
        st.write("**Indexed files:**")
        for name in st.session_state.indexed_files:
            st.write(f"- {name}")

    st.divider()
    if st.button("🔄 New Session", use_container_width=True):
        start_new_session()
        st.rerun()

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("💬 RAG Chatbot — Enhanced")
st.caption("Runtime document uploads (PDF/CSV) + persistent chat memory")

if not get_api_key():
    st.info("Enter your Google API key in the sidebar to get started.")
    st.stop()

if st.session_state.vectorstore is None:
    st.info("Upload at least one PDF or CSV in the sidebar to build the knowledge base.")
    st.stop()

# Render existing transcript
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.caption(f"• {s}")

# New user turn
user_input = st.chat_input("Ask a question about your uploaded documents...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Task 2: the chain's `memory` already holds the full chat
            # history, so this call is automatically conditioned on all
            # prior turns -- we only pass the new question here.
            result = st.session_state.chain.invoke({"question": user_input})
            answer = result["answer"]
            sources = sorted({
                doc.metadata.get("source", "unknown")
                for doc in result.get("source_documents", [])
            })

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.caption(f"• {s}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
