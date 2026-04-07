from src.data_loader import load_data
from src.eda import run_eda
from src.preprocessing import preprocess_data
from src.model import train_models
from src.evaluate import evaluate_models
from src.utils import save_outputs
from src.logger import setup_logger

logger = setup_logger()


def main():
    try:
        logger.info("Project execution started")

        df = load_data("data/credit.csv")

        run_eda(df)

        cleaned_df, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = preprocess_data(df)

        models = train_models(X_train_scaled, y_train)

        results_df = evaluate_models(models, X_test_scaled, y_test, X_train_scaled, y_train)

        best_model_name = results_df.sort_values(by="Accuracy", ascending=False).iloc[0]["Model"]
        best_model = models[best_model_name]

        save_outputs(cleaned_df, results_df, best_model)

        print("\nModel Comparison:\n")
        print(results_df[["Model", "Accuracy", "Precision", "Recall", "F1 Score", "CV Mean Accuracy"]])

        print(f"\nBest Model: {best_model_name}")
        logger.info(f"Best model selected: {best_model_name}")
        logger.info("Project execution completed successfully")

    except Exception as e:
        logger.error(f"Project failed: {e}")
        print(f"Error: {e}")


if __name__ == "__main__":
    main()