import os
import joblib
from src.logger import setup_logger

logger = setup_logger()


def save_outputs(cleaned_df, results_df, best_model):
    try:
        os.makedirs("outputs", exist_ok=True)
        os.makedirs("models", exist_ok=True)

        cleaned_df.to_csv("outputs/cleaned_data.csv", index=False)
        results_df.to_csv("outputs/model_results.csv", index=False)
        joblib.dump(best_model, "models/best_model.pkl")

        logger.info("Outputs saved successfully")

    except Exception as e:
        logger.error(f"Saving outputs failed: {e}")
        raise