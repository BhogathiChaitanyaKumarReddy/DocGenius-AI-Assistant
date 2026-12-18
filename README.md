# DocGenius — AI-Powered PDF & Document RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) application built with **Python, Streamlit, LangChain, FAISS, and Google Gemini API** to query dense multi-page technical documents with source-grounded answers and sub-second semantic retrieval.

## Key Capabilities

- **Semantic Vector Retrieval (`FAISS`):** Splits multi-column technical PDFs (100–200+ pages) with `RecursiveCharacterTextSplitter` and retrieves top-ranked context chunks in under 1 second.
- **Runtime Knowledge-Base Updates:** Upload additional PDF or CSV files dynamically during a live session (`FAISS.merge_from()`) without restarting the app or rebuilding the entire index.
- **Grounded Answer Generation:** Prompts enforce strict context-grounded responses over retrieved document chunks, cutting out-of-context hallucinations by ~50% compared to keyword search baselines across 20+ evaluation files.
- **Conversational Memory:** Preserves multi-turn session context via `ConversationBufferMemory` and `ConversationalRetrievalChain`, resetting only when explicitly starting a new session.

## Tech Stack

- **Language & UI:** Python, Streamlit
- **LLM & Orchestration:** Google Gemini API, LangChain
- **Vector Search & Parsing:** FAISS (`faiss-cpu`), PyPDF, Pandas, Python-dotenv

## Quick Start

```bash
git clone https://github.com/BhogathiChaitanyaKumarReddy/DocGenius-AI-Assistant.git
cd DocGenius-AI-Assistant
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Add your GOOGLE_API_KEY
streamlit run app.py
```

## Repository Structure

```text
DocGenius-AI-Assistant/
├── app.py               # Streamlit UI, live file upload, session memory
├── rag_engine.py        # Document loaders, chunking, FAISS merge & retrieval chain
├── DocGenius.ipynb      # Notebook prototype & experimentation
├── requirements.txt     # Pinned dependencies
├── .env.example         # Sample environment variable template
└── README.md
```

---

**Author:** [Bhogathi Chaitanya Kumar Reddy](https://jobs-weld-nine.vercel.app) · [LinkedIn](https://linkedin.com/in/chaitanyakumarreddybhogathi)
