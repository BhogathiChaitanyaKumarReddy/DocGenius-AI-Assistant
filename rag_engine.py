"""
rag_engine.py
--------------
Core RAG logic for the enhanced chatbot:
  - Load PDF and CSV files into LangChain Documents
  - Split, embed, and index them in a FAISS vector store
  - Merge new documents into an EXISTING vector store at runtime (Task 1)
  - Build a conversational retrieval chain that uses chat history (Task 2)

This module is UI-agnostic on purpose so it can be reused from Streamlit,
a CLI, or tests.
"""

import os
import tempfile
from typing import List

import pandas as pd
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory


# ---------------------------------------------------------------------------
# Embeddings / LLM factory
# ---------------------------------------------------------------------------

def get_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    """Single place to configure the embedding model used across the app."""
    return GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key,
    )


def get_llm(api_key: str, temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=temperature,
        convert_system_message_to_human=True,
    )


# ---------------------------------------------------------------------------
# Task 1: Document loading + runtime knowledge-base updates
# ---------------------------------------------------------------------------

TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def load_pdf(file_path: str, source_name: str) -> List[Document]:
    """Load a PDF file into page-level Documents."""
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    for d in docs:
        d.metadata["source"] = source_name
    return docs


def load_csv(file_path: str, source_name: str) -> List[Document]:
    """
    Load a CSV file into one Document per row, so a question about a
    specific record retrieves that record's row rather than the whole file.
    """
    df = pd.read_csv(file_path)
    docs = []
    for i, row in df.iterrows():
        content = "\n".join(f"{col}: {row[col]}" for col in df.columns)
        docs.append(
            Document(
                page_content=content,
                metadata={"source": source_name, "row": int(i)},
            )
        )
    return docs


def process_uploaded_file(uploaded_file, api_key: str) -> List[Document]:
    """
    Accepts a Streamlit UploadedFile (PDF or CSV), writes it to a temp path
    (loaders need a real file path), loads it into Documents, and splits
    it into retrieval-sized chunks.
    """
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    if suffix not in (".pdf", ".csv"):
        raise ValueError(f"Unsupported file type: {suffix}. Only .pdf and .csv are accepted.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            raw_docs = load_pdf(tmp_path, source_name=uploaded_file.name)
        else:
            raw_docs = load_csv(tmp_path, source_name=uploaded_file.name)
    finally:
        os.remove(tmp_path)

    # CSV rows are already small; only re-split PDFs (avoids pointlessly
    # re-chunking single-line row documents).
    if suffix == ".pdf":
        return TEXT_SPLITTER.split_documents(raw_docs)
    return raw_docs


def build_or_update_vectorstore(
    new_docs: List[Document],
    api_key: str,
    existing_store: FAISS = None,
) -> FAISS:
    """
    Task 1 core requirement: update the vector DB dynamically, without
    rebuilding the whole index or restarting the app.

    - If no store exists yet, create one from new_docs.
    - If a store already exists, embed only the new_docs and merge them
      into the existing FAISS index in place (FAISS.merge_from).
    """
    embeddings = get_embeddings(api_key)

    if existing_store is None:
        return FAISS.from_documents(new_docs, embeddings)

    incoming_store = FAISS.from_documents(new_docs, embeddings)
    existing_store.merge_from(incoming_store)
    return existing_store


# ---------------------------------------------------------------------------
# Task 2: Conversational chain with chat history
# ---------------------------------------------------------------------------

def build_conversational_chain(
    vectorstore: FAISS,
    api_key: str,
    memory: ConversationBufferMemory = None,
) -> ConversationalRetrievalChain:
    """
    Builds a ConversationalRetrievalChain, which:
      - condenses the chat history + new question into a standalone query
      - retrieves relevant chunks from the (possibly just-updated) FAISS store
      - answers using the LLM, grounded in those chunks

    Passing in an existing `memory` object lets the same conversation buffer
    persist across reruns (Streamlit reruns the whole script on every
    interaction, so memory must live in st.session_state, not here).
    """
    llm = get_llm(api_key)

    if memory is None:
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
        output_key="answer",
    )
    return chain
