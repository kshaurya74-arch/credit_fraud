import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Load the dataset
df = pd.read_csv("data/raw/creditcard.csv")

# First split: Train (70%) / Temp (30%)
train, temp = train_test_split(
    df, 
    test_size=0.3, 
    stratify=df['Class'],  # Keeps fraud ratio consistent
    random_state=42
)

# Second split: Temp into Validation (15%) / Test (15%)
val, test = train_test_split(
    temp, 
    test_size=0.5, 
    stratify=temp['Class'], 
    random_state=42
)

# Create folder to save splits
os.makedirs("data/splits", exist_ok=True)

# Save CSV files
train.to_csv("data/splits/train.csv", index=False)
val.to_csv("data/splits/val.csv", index=False)
test.to_csv("data/splits/test.csv", index=False)

print("✅ Train/Validation/Test splits created in data/splits/")