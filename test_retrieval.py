import random
import pandas as pd

from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer

# Load model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Load vector store
client = PersistentClient(path="./chroma_db")
collection = client.get_collection("medical_qa")

def retrieve_answer(question, k=1):
    embedding = model.encode([question])
    results = collection.query(
        query_embeddings=embedding,
        n_results=k
    )
    return results

# ----------------------------------
# Print 5 random questions from DB
# ----------------------------------
print("\n🎯 Testing Retrieval (5 samples)\n")

# Fetch IDs
all_items = collection.get(include=["metadatas"], limit=20000)
ids = all_items["ids"]
metas = all_items["metadatas"]

# Pick 5 random items
indices = random.sample(range(len(ids)), 5)

for idx in indices:
    q_id = ids[idx]
    answer = metas[idx]["answer"]

    # Reconstruct question from ID
    # ID format: prefix_index
    prefix, num = q_id.split("_")
    if prefix == "mediqa":
        import pandas as pd
        df = pd.read_csv("preprocessed_mediqa.csv")
        question = df.iloc[int(num)]["question"]
    else:
        df = pd.read_csv("preprocessed_medquad.csv")
        question = df.iloc[int(num)]["question"]

    print(f"\n🔹 Question: {question}\n")
    print(f"🔸 Stored Answer: {answer[:200]}...\n")

    # Now retrieve from Chroma
    res = retrieve_answer(question)
    retrieved_answer = res["metadatas"][0][0]["answer"]
    print(f"🔹 Retrieved Answer: {retrieved_answer[:200]}...\n")
    print("-" * 50)
