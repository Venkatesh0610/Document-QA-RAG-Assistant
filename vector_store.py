import streamlit as st
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

@st.cache_resource
def get_embeddings():
    """Cache the embedding model so it only loads once into memory."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def create_vector_store(chunks):
    if not chunks:
        raise ValueError("Cannot create a FAISS index without chunks.")
    return FAISS.from_documents(chunks, get_embeddings())

def save_vector_store(vector_store, index_path):
    path = Path(index_path)
    path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(path))

def load_vector_store(index_path):
    """Load only a trusted local index created by this application."""
    path = Path(index_path)
    if not (path / "index.faiss").exists() or not (path / "index.pkl").exists():
        raise FileNotFoundError(f"No saved FAISS index found in {path.resolve()}")
    return FAISS.load_local(str(path), get_embeddings(), allow_dangerous_deserialization=True)