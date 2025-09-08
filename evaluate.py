import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
import argparse

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--model_path", required=True, help="Path to trained model (.pkl)")
parser.add_argument("--test_csv", required=True, help="Path to test CSV")
args = parser.parse_args()

# Load model
model = joblib.load(args.model_path)

# Load test data
df_test = pd.read_csv(args.test_csv)
X_test = df_test.drop(columns=['Class']).values
y_test = df_test['Class'].values

# Predict
y_pred = model.predict(X_test)

# Metrics
roc = roc_auc_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"✅ Model Evaluation:")
print(f"ROC-AUC: {roc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"Confusion Matrix:\n{cm}")