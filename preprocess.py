import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import argparse
import os

def preprocess(input_path, output_path):
    # Load CSV
    df = pd.read_csv(input_path)

    # Scale 'Amount' and 'Time'
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df['Time'] = scaler.fit_transform(df[['Time']])

    # Create folder if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save preprocessed data as compressed npz
    np.savez_compressed(output_path, data=df.values, columns=df.columns)

    print(f"✅ Preprocessed data saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to raw CSV")
    parser.add_argument("--output", required=True, help="Path to save preprocessed npz")
    args = parser.parse_args()

    preprocess(args.input, args.output)