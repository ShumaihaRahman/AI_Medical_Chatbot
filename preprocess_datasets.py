# preprocess_datasets.py
import pandas as pd
from datasets import load_dataset

# ------------------------
# Step 1 — MEDIQA-QA
# ------------------------
print("Loading MEDIQA-QA...")
mediqa = load_dataset("bigbio/mediqa_qa", "mediqa_qa_bigbio_qa", trust_remote_code=True)
train_ds = mediqa['train_live_qa_med']

# Convert to DataFrame
df_mediqa = pd.DataFrame(train_ds)

# Keep only question and answer
df_mediqa = df_mediqa[['question', 'answer']]

# Convert any list-type columns to strings
df_mediqa['question'] = df_mediqa['question'].apply(lambda x: ' '.join(x) if isinstance(x, list) else x)
df_mediqa['answer'] = df_mediqa['answer'].apply(lambda x: ' '.join(x) if isinstance(x, list) else x)

# Drop duplicates and empty rows
df_mediqa = df_mediqa.drop_duplicates().dropna()


# Optional: truncate long text
df_mediqa['question'] = df_mediqa['question'].str[:512]
df_mediqa['answer'] = df_mediqa['answer'].str[:1024]

print(f"MEDIQA-QA: {len(df_mediqa)} rows after preprocessing")
print(df_mediqa.head())

# Save to CSV
df_mediqa.to_csv("preprocessed_mediqa.csv", index=False)
print("Saved preprocessed_mediqa.csv\n")

# ------------------------
# Step 2 — MedQuad
# ------------------------
print("Loading MedQuad...")
medquad = load_dataset("Laurent1/MedQuad-MedicalQnADataset_128tokens_max")
train_medquad = medquad['train']

# Convert to DataFrame
df_medquad = pd.DataFrame(train_medquad)

# Split text into question and answer
def split_instruction_response(row):
    text = row['text']
    if '### Instruction:' in text and '### Response:' in text:
        question = text.split('### Instruction:')[1].split('### Response:')[0].strip()
        answer = text.split('### Response:')[1].strip()
        return pd.Series([question, answer])
    else:
        return pd.Series([None, None])

df_medquad[['question', 'answer']] = df_medquad.apply(split_instruction_response, axis=1)

# Drop empty rows
df_medquad = df_medquad.dropna()
print(f"MedQuad: {len(df_medquad)} rows after preprocessing")
print(df_medquad.head())

# Save to CSV
df_medquad.to_csv("preprocessed_medquad.csv", index=False)
print("Saved preprocessed_medquad.csv\n")

print("✅ All preprocessing complete!")
