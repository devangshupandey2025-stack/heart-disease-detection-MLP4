from pathlib import Path
import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def save_model(model, model_name):

    model_path = MODEL_DIR / f"{model_name}.pkl"

    joblib.dump(model, model_path)

    print(f"\n Model saved successfully!")
    print(f"Location: {model_path}")

    return model_path


def load_model(model_name):

    model_path = MODEL_DIR / f"{model_name}.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"No saved model found at:\n{model_path}"
        )

    model = joblib.load(model_path)

    print(f"\n Model loaded successfully!")
    print(f"Location: {model_path}")

    return model