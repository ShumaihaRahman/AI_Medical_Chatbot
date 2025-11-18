# rag_backend_setup.py

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Use the same MiniLM model as embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to your persistent ChromaDB
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

print("✅ Chroma vector store connected and ready for RAG!")
