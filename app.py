import streamlit as st
import pandas as pd
import joblib
import os

st.title("Credit Card Fraud Detection App")

# Upload CSV
uploaded_file = st.file_uploader("Upload CSV with transactions", type="csv")

# Select model
model_choice = st.selectbox("Select trained model", ["xgb_model.pkl", "rf_model.pkl"])

# Run prediction
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Uploaded Data:")
    st.dataframe(df.head(20))   # show more rows

    # Show class distribution
    if 'Class' in df.columns:
        st.subheader("Class Distribution")
        class_counts = df['Class'].value_counts()
        st.write(class_counts)
        st.write("Percentage Distribution:")
        st.write(class_counts / len(df) * 100)
    else:
        st.warning("⚠️ No 'Class' column found in uploaded file")

    # Load model
    model_path = os.path.join("models", model_choice)
    model = joblib.load(model_path)

    # Prepare features (drop Class column if present)
    if 'Class' in df.columns:
        X = df.drop(columns=['Class'])
    else:
        X = df

    # Predict
    predictions = model.predict(X)
    df['Predicted_Class'] = predictions

    st.write("Predictions:")
    st.dataframe(df.head(20))

    # Download predictions
    df.to_csv("predictions_app.csv", index=False)
    st.success("✅ Predictions saved to predictions_app.csv")