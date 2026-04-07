import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import cross_val_score, StratifiedKFold
from src.logger import setup_logger

logger = setup_logger()


def evaluate_models(models, X_test_scaled, y_test, X_train_scaled, y_train):
    try:
        logger.info("Evaluating models")

        results = []

        for name, model in models.items():
            y_pred = model.predict(X_test_scaled)

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)

            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")

            logger.info(f"{name} Accuracy: {accuracy:.4f}")
            logger.info(f"{name} CV Mean Accuracy: {cv_scores.mean():.4f}")

            results.append({
                "Model": name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "CV Mean Accuracy": cv_scores.mean(),
                "CV Std": cv_scores.std(),
                "Confusion Matrix": cm.tolist()
            })

        results_df = pd.DataFrame(results)
        logger.info("Evaluation completed successfully")
        return results_df

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise