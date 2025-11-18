from datasets import load_dataset

# Load MedQuad dataset (128 tokens max version, small-medium)
medquad = load_dataset("Laurent1/MedQuad-MedicalQnADataset_128tokens_max")

# Print dataset overview
print("MedQuad dataset loaded successfully!")
print(medquad)

# First 5 samples
print("\nFirst 5 samples:")
for i in range(5):
    print(medquad['train'][i])
