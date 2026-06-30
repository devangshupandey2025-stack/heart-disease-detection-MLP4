from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

def top_features(model, feature_names, top_n=10):

    feature_df = pd.DataFrame({
        "Feature":feature_names,
        "Importance":model.feature_importances_
    })

    feature_df = feature_df.sort_values(
        by = "Importance",
        ascending = False
    )

    return feature_df.head(top_n)

def plot_feature_importance(model, feature_names):
    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    feature_df = feature_df.sort_values(
        by = "Importance",
        ascending = True
    )

    plt.figure(figsize=(10,6))

    plt.barh(
        feature_df["Feature"],
        feature_df["Importance"]
    )
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()