import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from src.logger import setup_logger

logger = setup_logger()


def preprocess_data(df: pd.DataFrame):
    try:
        logger.info("Starting preprocessing")

        df = df.copy()

        # Fill missing values
        df["Gender"] = df["Gender"].fillna("Male")
        df["Married"] = df["Married"].fillna(df["Married"].mode()[0])
        df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
        df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])
        df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])
        df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])
        df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

        logger.info("Missing values handled successfully")

        # Drop ID column
        if "Loan_ID" in df.columns:
            df = df.drop("Loan_ID", axis=1)

        # Encode categorical features
        df = pd.get_dummies(
            df,
            columns=["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"],
            dtype=int
        )

        # Encode target
        df["Loan_Approved"] = df["Loan_Approved"].replace({"Y": 1, "N": 0})

        # Split features and target
        X = df.drop("Loan_Approved", axis=1)
        y = df["Loan_Approved"]

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # Scaling
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        logger.info("Preprocessing completed successfully")

        return df, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler

    except KeyError as e:
        logger.error(f"Missing expected column: {e}")
        raise
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        raise