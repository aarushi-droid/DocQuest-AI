import torch
if not hasattr(torch, '__path__'):
    torch.__path__ = []

import sys
import os
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from ingest.extractor import extract_text_from_file
from vectorstore.chroma_handler import chunk_document, store_chunks_in_chroma, clear_chroma_store
from llm.answer_engine import get_multi_answer_response
from dotenv import load_dotenv
from datetime import datetime
from history.chatlog import save_history, load_history

load_dotenv()
st.set_page_config(page_title="📄 Multi-StepAnswer QA Bot", layout="wide")
os.makedirs("history", exist_ok=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_history()

st.title("📄 Multi-Step Question Answer Bot")
st.markdown("Upload a **PDF, DOCX, or TXT**, ask a question, and get **multiple multi-step answers** with context.")

# --- Sidebar ---
with st.sidebar:
    st.header("📂 Upload & Settings")

    if st.button("🧹 New Chat"):
        st.session_state.chat_history = []
        save_history([])
        st.rerun()

    uploaded_file = st.file_uploader("Upload a Document", type=["pdf", "docx", "txt"])
    chunk_size = st.slider("Chunk Size", 256, 1024, 512, step=64)
    chunk_overlap = st.slider("Chunk Overlap", 0, 512, 64, step=32)

    if uploaded_file:
        with st.spinner("🔍 Processing Document..."):
            os.makedirs("assets", exist_ok=True)
            file_path = os.path.join("assets", uploaded_file.name)

            with open(file_path, "wb") as f:
                f.write(uploaded_file.read())

            clear_chroma_store()

            raw_text = extract_text_from_file(file_path)
            chunks = chunk_document(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            store_chunks_in_chroma(chunks)

            st.success("✅ Document processed and indexed.")

    if st.button("⬇️ Export Chat as TXT"):
        if st.session_state.chat_history:
            with open("chat_history.txt", "w", encoding="utf-8") as f:
                for item in st.session_state.chat_history:
                    f.write(f"[{item['time']}] You: {item['question']}\n")
                    f.write(f"Answer:\n{item['answer']}\n\n")
            st.success("✅ Exported as `chat_history.txt`")
        else:
            st.warning("⚠️ No chat history to export.")

# --- Chat Interface ---
with st.container():
    question = st.text_input("💬 Ask your question:")

    if question:
        with st.spinner("🧠 Generating answers..."):
            answer, sources = get_multi_answer_response(question)
            timestamp = datetime.now().strftime("%H:%M:%S")
            st.session_state.chat_history.append({
                "question": question,
                "answer": answer,
                "time": timestamp
            })
            save_history(st.session_state.chat_history)

    for i, item in enumerate(reversed(st.session_state.chat_history)):
        with st.chat_message("user"):
            st.markdown(f"**You:** {item['question']}")

        answers = item["answer"].split("Answer ")
        for j, ans in enumerate(answers):
            ans = ans.strip()
            if ans:
                with st.chat_message("assistant"):
                    st.markdown(f"**Answer {j} ({item['time']}):**\n\n{ans}")
                    if st.button("👍 I prefer this", key=f"vote-{i}-{j}"):
                        st.success("✅ Feedback recorded.")

# --- Source Viewer ---
if st.checkbox("🔍 Show Source Chunks"):
    if st.session_state.chat_history:
        last_question = st.session_state.chat_history[-1]["question"]
        _, sources = get_multi_answer_response(last_question)
        for i, doc in enumerate(sources):
            st.markdown(f"**📌 Source {i + 1}:**\n```\n{doc.page_content[:800]}\n```")
    else:
        st.info("Ask a question to see source documents.")
