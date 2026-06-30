from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions),
    }


def display_classification_report(model, X_test, y_test):

    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))


def plot_confusion_matrix(model, X_test, y_test, model_name):

    plt.figure(figsize=(6, 5))

    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        cmap="Blues"
    )

    plt.title(f"{model_name} Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    )

    plt.show()


def compare_models(results):

    comparison_df = pd.DataFrame(results).T

    comparison_df = comparison_df.sort_values(
        by="Accuracy",
        ascending=False
    )

    print("\n")
    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    print(comparison_df.round(4))

    return comparison_df