from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from src.logger import setup_logger

logger = setup_logger()


def train_models(X_train_scaled, y_train):
    try:
        logger.info("Training models")

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42)
        }

        trained_models = {}

        for name, model in models.items():
            logger.info(f"Training {name}")
            model.fit(X_train_scaled, y_train)
            trained_models[name] = model

        logger.info("All models trained successfully")
        return trained_models

    except Exception as e:
        logger.error(f"Model training failed: {e}")
        raise