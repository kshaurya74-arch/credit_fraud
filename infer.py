import pandas as pd
import numpy as np
import joblib
import argparse

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--model_path", required=True, help="Path to trained model (.pkl)")
parser.add_argument("--input_csv", required=True, help="Path to new transaction CSV")
parser.add_argument("--output_csv", required=True, help="Path to save predictions")
args = parser.parse_args()

# Load model
model = joblib.load(args.model_path)

# Load new transactions
df_new = pd.read_csv(args.input_csv)
X_new = df_new.values  # assume all columns are same as training except 'Class'

# Predict fraud (0 = normal, 1 = fraud)
y_pred = model.predict(X_new)

# Save predictions
df_new['Predicted_Class'] = y_pred
df_new.to_csv(args.output_csv, index=False)

print(f"✅ Predictions saved to {args.output_csv}")