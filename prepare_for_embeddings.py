import pandas as pd

# Load preprocessed MEDIQA-QA
df_mediqa = pd.read_csv("preprocessed_mediqa.csv")
print("MEDIQA-QA loaded:")
print(f"Rows: {len(df_mediqa)}")
print(df_mediqa.head(), "\n")

# Load preprocessed MedQuad
df_medquad = pd.read_csv("preprocessed_medquad.csv")
print("MedQuad loaded:")
print(f"Rows: {len(df_medquad)}")
print(df_medquad.head(), "\n")

# Check for empty questions or answers
print("MEDIQA-QA empty rows:")
print(df_mediqa[df_mediqa['question'].isna() | df_mediqa['answer'].isna()])

print("MedQuad empty rows:")
print(df_medquad[df_medquad['question'].isna() | df_medquad['answer'].isna()])

# Optional: check duplicates
print("MEDIQA-QA duplicate rows:", df_mediqa.duplicated().sum())
print("MedQuad duplicate rows:", df_medquad.duplicated().sum())


from sentence_transformers import SentenceTransformer

# Load a small, fast model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Example: embed first 5 questions from MedQuad
sample_questions = df_medquad['question'].head(5).tolist()
embeddings = model.encode(sample_questions)

print("Sample embeddings shape:", embeddings.shape)
