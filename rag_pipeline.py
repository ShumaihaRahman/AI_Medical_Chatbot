from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableMap

import os
from dotenv import load_dotenv 

# --- Load environment variables ---
load_dotenv()

# ---------------------------
# 1. Load vectorstore
# ---------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ---------------------------
# 2. Set up LLM
# ---------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ---------------------------
# 3. Prompt template
# ---------------------------
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a medical assistant. Use ONLY the provided context to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""
)

# ---------------------------
# 4. RAG chain
# ---------------------------
def docs_to_text(docs):
    return "\n\n".join(d.page_content for d in docs)

rag_chain = (
    RunnableMap({
        "context": retriever | docs_to_text,
        "question": lambda x: x
    })
    | prompt
    | llm
)

print("✅ RAG pipeline ready! (Key loaded securely)")

# ---------------------------
# 5. RUN THE PIPELINE
# ---------------------------

if __name__ == "__main__":
    user_q = input("\nAsk a medical question: ")
    response = rag_chain.invoke(user_q)
    print("\n--- Answer ---\n")
    print(response.content)
