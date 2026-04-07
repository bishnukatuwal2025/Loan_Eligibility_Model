import os
import matplotlib.pyplot as plt
import seaborn as sns
from src.logger import setup_logger

logger = setup_logger()


def run_eda(df):
    try:
        os.makedirs("outputs", exist_ok=True)

        logger.info("Running EDA")

        # Target variable distribution
        plt.figure(figsize=(6, 4))
        sns.countplot(x="Loan_Approved", data=df)
        plt.title("Loan Approval Distribution")
        plt.tight_layout()
        plt.savefig("outputs/target_distribution.png")
        plt.close()

        # Missing values plot
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if not missing.empty:
            plt.figure(figsize=(8, 4))
            missing.sort_values(ascending=False).plot(kind="bar")
            plt.title("Missing Values by Feature")
            plt.tight_layout()
            plt.savefig("outputs/missing_values.png")
            plt.close()

        # Numerical distributions
        numeric_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]
        for col in numeric_cols:
            if col in df.columns:
                plt.figure(figsize=(6, 4))
                sns.histplot(df[col], kde=True)
                plt.title(f"{col} Distribution")
                plt.tight_layout()
                plt.savefig(f"outputs/{col}_distribution.png")
                plt.close()

        logger.info("EDA completed successfully")

    except Exception as e:
        logger.error(f"EDA failed: {e}")
        raise