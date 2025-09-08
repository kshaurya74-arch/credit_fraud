import os

# Make sure data/raw folder exists
os.makedirs("data/raw", exist_ok=True)

# Use Kaggle API to download and unzip dataset
os.system("kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip")

print("✅ Dataset downloaded to data/raw/")