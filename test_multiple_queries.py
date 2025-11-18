# test_multiple_queries.py
import pandas as pd
import random
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
import argparse
import time

def run_test(df_queries, model, collection, n_queries=200, top_k=3, outfile="retrieval_test_results.csv"):
    if n_queries < len(df_queries):
        dfq = df_queries.sample(n_queries, random_state=1).reset_index(drop=True)
    else:
        dfq = df_queries.copy()

    rows = []
    for i, row in dfq.iterrows():
        q_text = row['question']
        true_ans = row['answer']
        emb = model.encode([q_text])
        res = collection.query(query_embeddings=emb, n_results=top_k)
        retrieved = res["metadatas"][0]  # list of metadata dicts
        retrieved_answers = [m.get("answer","") for m in retrieved]
        rows.append({
            "query_index": i,
            "query": q_text,
            "true_answer": true_ans,
            "retrieved_1": retrieved_answers[0] if len(retrieved_answers)>0 else "",
            "retrieved_2": retrieved_answers[1] if len(retrieved_answers)>1 else "",
            "retrieved_3": retrieved_answers[2] if len(retrieved_answers)>2 else "",
        })
        if i % 50 == 0 and i>0:
            print(f"Processed {i} queries...")
    df_out = pd.DataFrame(rows)
    df_out.to_csv(outfile, index=False)
    print("Saved", outfile)
    return df_out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries_csv", default="preprocessed_medquad.csv")
    parser.add_argument("--n_queries", type=int, default=200)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--outfile", default="retrieval_test_results.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.queries_csv)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    client = PersistentClient(path="./chroma_db")
    collection = client.get_collection("medical_qa")

    print("Running retrieval test...")
    run_test(df, model, collection, n_queries=args.n_queries, top_k=args.top_k, outfile=args.outfile)

