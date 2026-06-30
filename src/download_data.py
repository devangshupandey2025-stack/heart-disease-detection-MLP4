from pathlib import Path
import shutil
import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

def download_dataset():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(
        kagglehub.dataset_download(
            "johnsmith88/heart-disease-dataset"
        )
    )

    csv_file = list(dataset_path.glob("*.csv"))[0]
    destination = RAW_DATA_DIR / "heart.csv"

    shutil.copy(csv_file, destination)
    print(f"Dataset saved to: {destination}")

if __name__ == "main":
    download_dataset()