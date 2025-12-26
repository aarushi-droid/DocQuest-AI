import os
from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from vectorstore.chroma_handler import load_chroma_db

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def get_llm_model():
    return ChatGroq(
        model="llama3-8b-8192",
        temperature=0.6,
        api_key=GROQ_API_KEY,
    )

def build_rag_chain(retriever):
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are a helpful and knowledgeable assistant. Based on the given context, answer the following question in a clear, logical, and multi-step format.

Use numbered steps or bullet points to break down the reasoning process and the final answer. If the question is open-ended or complex, provide a structured breakdown of your thought process.

Context:
{context}

Question:
{question}

Answer (in multi-step format):
"""
    )

    return RetrievalQA.from_chain_type(
        llm=get_llm_model(),
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt_template},
        return_source_documents=True,
    )


def get_multi_answer_response(query):
    # Always reload the DB from disk to ensure it's current
    vectordb = load_chroma_db()
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    chain = build_rag_chain(retriever=retriever)
    result = chain(query)
    return result["result"], result["source_documents"]
