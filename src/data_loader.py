from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "heart.csv"

def load_data():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found.\n"
            "Run download_data.py first."
        )
    df = pd.read_csv(RAW_DATA_PATH)
    return df

if __name__ == "main":
    dataframe = load_data()
    print(dataframe.head())