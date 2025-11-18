import pandas as pd
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient

# -------------------------------
# Load datasets
# -------------------------------
mediqa = pd.read_csv("preprocessed_mediqa.csv")
medquad = pd.read_csv("preprocessed_medquad.csv")

print("MEDIQA-QA:", mediqa.shape)
print("MedQuad:", medquad.shape)

# -------------------------------
# Prepare model
# -------------------------------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# -------------------------------
# Init Chroma DB (persistent)
# -------------------------------
chroma_client = PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(
    name="medical_qa",
    metadata={"hnsw:space": "cosine"}
)

# -------------------------------
# Create embeddings and insert
# -------------------------------
def add_dataset(df, prefix):
    ids = [f"{prefix}_{i}" for i in range(len(df))]
    texts = df["question"].tolist()
    answers = df["answer"].tolist()

    print(f"Encoding {prefix}...")
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)

    metadata = [{"answer": a} for a in answers]

    # Chroma insert limit fix
    max_batch = 5000
    for i in range(0, len(ids), max_batch):
        collection.add(
            ids=ids[i:i+max_batch],
            embeddings=embeddings[i:i+max_batch],
            metadatas=metadata[i:i+max_batch]
        )

    print(f"Inserted {len(texts)} rows from {prefix}.")


add_dataset(mediqa, "mediqa")
add_dataset(medquad, "medquad")

print("✅ Embeddings stored in ChromaDB!")
