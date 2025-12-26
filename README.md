# DocQuest-AI: Document based Question answering chatbot


A document-based Question Answering chatbot that uses Retrieval-Augmented Generation (RAG) to answer user queries from uploaded documents using Large Language Models.

---

## Features
- Document ingestion (PDF / TXT)
- Text chunking and embedding generation
- Vector search using ChromaDB
- Context-aware answer generation using LLM
- Streamlit-based user interface
- Maintains basic chat history

---

## Tech Stack
- Python
- Streamlit
- LangChain
- ChromaDB
- LLM (Groq / OpenAI)
- Sentence Transformers / Embeddings

---

## How It Works (High-Level)
1. Documents are ingested and split into smaller text chunks.
2. Each chunk is converted into vector embeddings.
3. Embeddings are stored in a Chroma vector database.
4. User queries are converted into embeddings.
5. Relevant document chunks are retrieved using similarity search.
6. The retrieved context is passed to the LLM to generate a final answer.

This approach ensures accurate, document-grounded responses instead of hallucinated answers.

---

## Project Structure
```text
qachatbot/
│
├── app/                # Streamlit UI components
├── ingest/             # Document ingestion and parsing
├── llm/                # LLM answer generation logic
├── vectorstore/        # ChromaDB handling
├── assets/             # UI assets
├── streamlit_app.py    # Main Streamlit app
├── test_ingestion.py   # Ingestion test script
├── requirements.txt
└── README.md
