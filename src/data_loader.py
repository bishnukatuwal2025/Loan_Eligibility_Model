import pandas as pd
from src.logger import setup_logger

logger = setup_logger()


def load_data(file_path: str) -> pd.DataFrame:
    try:
        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except pd.errors.EmptyDataError:
        logger.error("The CSV file is empty.")
        raise
    except Exception as e:
        logger.error(f"Unexpected error while loading data: {e}")
        raise