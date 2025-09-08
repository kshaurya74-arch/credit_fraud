# Credit Card Fraud Detection 🚨💳

A machine learning project to detect fraudulent credit card transactions using **Random Forest** and **XGBoost** models, with an interactive **Streamlit** web app.

---

## 📂 Project Structure

credit-card-fraud-detection/
│── models/ # Saved models (rf_model.pkl, xgb_model.pkl)
│── src/
│ ├── credit_fraud/
│ │ ├── preprocess.py # Data preprocessing script
│ │ ├── train.py # Model training script
│── app.py # Streamlit web app
│── requirements.txt # Dependencies
│── README.md # Project documentation

yaml
Copy code

---

## ⚙️ Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
Create a virtual environment:

bash
Copy code
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows
Install dependencies:

bash
Copy code
pip install -r requirements.txt
🛠️ Usage
1. Preprocess the Data
bash
Copy code
python src/credit_fraud/preprocess.py --input data/raw.csv --output data/processed.csv
2. Train a Model
bash
Copy code

# gitignore files 
1. Data- https://drive.google.com/drive/folders/1Q28mVJValSG4DUFBnDbO688_5CNvg-Ie?usp=drive_link
2. Models- https://drive.google.com/drive/folders/1IWhBIMcs-P4OXeXo_79PaEO8bdx5XYnE?usp=drive_link

# Random Forest
python src/credit_fraud/train.py --model rf

# XGBoost
python src/credit_fraud/train.py --model xgb
3. Run the Streamlit App
bash
Copy code
streamlit run app.py
📊 Streamlit App Features
Upload a CSV file of transactions

Choose between trained models (rf_model.pkl, xgb_model.pkl)

Get fraud predictions with an option to download results

View uploaded data in an interactive table

📑 Dataset
The project expects transaction data with 30 columns (V1–V28, Amount, Class) where:

V1–V28 → PCA anonymized features

Amount → Transaction amount

Class → 0 = Legit, 1 = Fraud

(Sample dataset provided in data/)

🧪 Example Prediction Flow
Upload a CSV file with transactions

App shows first few rows

Predictions are made

Fraudulent transactions are marked with Predicted_Class = 1

Results are saved in predictions_app.csv

🚀 Tech Stack
Python 3.9+

scikit-learn

XGBoost

Pandas, NumPy

Streamlit

📌 Future Improvements
Add deep learning models (LSTM/Autoencoders)

Improve handling of imbalanced datasets

Deploy app on Streamlit Cloud / Heroku

