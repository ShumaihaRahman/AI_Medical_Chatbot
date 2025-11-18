import pandas as pd
from datetime import datetime

# Load counts
df_mediqa = pd.read_csv("preprocessed_mediqa.csv")
df_medquad = pd.read_csv("preprocessed_medquad.csv")

report_lines = []
report_lines.append(f"# Retrieval Report\nGenerated: {datetime.utcnow().isoformat()} UTC\n")
report_lines.append("## Datasets\n")
report_lines.append(f"- MEDIQA-QA: {len(df_mediqa)} rows\n- MedQuad: {len(df_medquad)} rows\n")

# Tuning results
tune_path = "tuning_results.csv"
try:
    tune = pd.read_csv(tune_path)
    report_lines.append(f"\n## Tuning Results ({tune_path})\n")
    report_lines.append(tune.to_markdown(index=False))
except FileNotFoundError:
    report_lines.append("\n## Tuning Results\nNo tuning_results.csv found. Run `tune_retrieval.py` first.\n")
except Exception as e:
    report_lines.append(f"\n## Tuning Results\nError loading {tune_path}: {e}\n")

# Retrieval test summary
retrieval_path = "retrieval_test_results.csv"
try:
    test = pd.read_csv(retrieval_path)
    report_lines.append(f"\n## Retrieval Test Summary (first 10 rows from {retrieval_path})\n")
    report_lines.append(test.head(10).to_markdown(index=False))
except FileNotFoundError:
    report_lines.append("\n## Retrieval Test Summary\nNo retrieval_test_results.csv found. Run `test_multiple_queries.py` first.\n")
except Exception as e:
    report_lines.append(f"\n## Retrieval Test Summary\nError loading {retrieval_path}: {e}\n")

# Recommendations
report_lines.append("\n## Recommendations\n")
report_lines.append("- Start with `top_k = 3` and consider reranking top 10 with a cross-encoder if you need higher precision.\n")
report_lines.append("- If exact-match@1 is low but exact-match@5 is okay, set `top_k` = 5 and rerank.\n")
report_lines.append("- Use similarity threshold (soft) during post-filter: discard docs with token-overlap < 0.1.\n")

with open("retrieval_report.md", "w", encoding="utf-8") as f:
    f.write("\n\n".join(report_lines))

print("Saved retrieval_report.md")
