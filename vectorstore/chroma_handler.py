import os
import shutil
import gc
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

CHROMA_DIR = "chroma_store"
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def chunk_document(raw_text, chunk_size=512, chunk_overlap=64):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
    )
    return splitter.create_documents([raw_text])

def clear_chroma_store():
    from chromadb import PersistentClient
    import gc

    try:
        if os.path.exists(CHROMA_DIR):
            # Connect to Chroma DB
            client = PersistentClient(path=CHROMA_DIR)
            
            # List and delete all collections
            collections = client.list_collections()
            for collection in collections:
                client.delete_collection(collection.name)

            # Clean up references
            gc.collect()

            # Remove the Chroma directory
            shutil.rmtree(CHROMA_DIR)
            print("✅ Chroma store cleared.")
    except Exception as e:
        print(f"⚠️ Could not clear Chroma store: {e}")


def store_chunks_in_chroma(docs, collection_name="qa_docs"):
    clear_chroma_store()
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embedding_model,
        persist_directory=CHROMA_DIR,
        collection_name=collection_name,
    )
    vectordb.persist()
    return vectordb

def load_chroma_db(collection_name="qa_docs"):
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embedding_model,
        collection_name=collection_name,
    )
