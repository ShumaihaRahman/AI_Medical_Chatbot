from datasets import load_dataset

# Load MEDIQA QA dataset (Parquet-friendly)
ds = load_dataset("bigbio/mediqa_qa", "mediqa_qa_bigbio_qa", trust_remote_code=True)

# Print dataset info
print("Dataset loaded successfully!")
print(ds)

# First 5 samples from train_live_qa_med
print("\nFirst 5 samples from train_live_qa_med:")
for i in range(5):
    print(ds['train_live_qa_med'][i])




