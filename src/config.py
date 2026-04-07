from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data"
RAW_DATA = DATA_DIR / "credit.csv"
PROCESSED_DATA = DATA_DIR / "Processed_Credit_Dataset.csv"

MODELS_DIR = PROJECT_DIR / "models"
MODEL_FILE = MODELS_DIR / "model.joblib"
SCALER_FILE = MODELS_DIR / "scaler.joblib"
FEATURES_FILE = MODELS_DIR / "features.json"

LOGS_DIR = PROJECT_DIR / "logs"
LOG_FILE = LOGS_DIR / "app.log"

TARGET = "Loan_Approved"