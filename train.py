import numpy as np
import pandas as pd
import os
import joblib
import argparse
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, f1_score

# Load preprocessed data
data_file = "data/processed/preprocessed.npz"
data = np.load(data_file)
X = data['data'][:, :-1]  # all columns except last
y = data['data'][:, -1]   # last column is 'Class'

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["rf", "xgb"], help="Model type")
parser.add_argument("--tune", action="store_true", help="Enable hyperparameter tuning")
args = parser.parse_args()

# Split into train/validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)

# Train model
if args.model == "rf":
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
elif args.model == "xgb":
    clf = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)

clf.fit(X_train, y_train)

# Validate
y_pred = clf.predict(X_val)
roc = roc_auc_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)

print(f"✅ {args.model} trained | ROC-AUC: {roc:.4f} | F1: {f1:.4f}")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(clf, f"models/{args.model}_model.pkl")
print(f"✅ Model saved to models/{args.model}_model.pkl")