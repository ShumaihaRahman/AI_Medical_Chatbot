# tune_retrieval.py (fixed)
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
import argparse
import re

def normalize_text(s):
    if pd.isna(s): return ""
    s = s.lower()
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def token_overlap(a, b):
    a_tokens = set(a.split())
    b_tokens = set(b.split())
    if len(a_tokens) == 0: return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens)

def run_tuning(df_queries, model, collection, topk_list):
    results = []

    for k in topk_list:
        exact_matches = []
        overlap_scores = []

        for idx, row in df_queries.iterrows():
            q = normalize_text(row['question'])
            true_ans = normalize_text(row['answer'])

            emb = model.encode([q])
            res = collection.query(
                query_embeddings=emb,
                n_results=k,
                include=["metadatas"]
            )

            # Retrieved answers
            retrieved = [
                normalize_text(m.get("answer", ""))
                for m in res["metadatas"][0]
            ]

            # Exact match
            exact_found = any(true_ans == r for r in retrieved)
            exact_matches.append(1 if exact_found else 0)

            # Token overlap (soft relevance score)
            if retrieved:
                overlap_scores.append(max([token_overlap(true_ans, r) for r in retrieved]))
            else:
                overlap_scores.append(0.0)

        results.append({
            "k": k,
            "exact_match_at_k": np.mean(exact_matches),
            "mean_token_overlap_at_k": np.mean(overlap_scores)
        })

        print(
            f"k={k}  exact@{k}={results[-1]['exact_match_at_k']:.3f}  "
            f"overlap@{k}={results[-1]['mean_token_overlap_at_k']:.3f}"
        )

    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries_csv", default="preprocessed_medquad.csv")
    parser.add_argument("--sample_n", type=int, default=200)
    parser.add_argument("--topk", nargs="+", type=int, default=[1,3,5,10])
    args = parser.parse_args()

    # Load queries
    df = pd.read_csv(args.queries_csv)
    if args.sample_n < len(df):
        df = df.sample(args.sample_n, random_state=42).reset_index(drop=True)

    # Load model + Chroma
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    client = PersistentClient(path="./chroma_db")
    collection = client.get_collection("medical_qa")

    print("Running tuning on:", args.queries_csv, "n=", len(df))
    df_res = run_tuning(df, model, collection, args.topk)
    df_res.to_csv("tuning_results.csv", index=False)
    print("Saved tuning_results.csv")
