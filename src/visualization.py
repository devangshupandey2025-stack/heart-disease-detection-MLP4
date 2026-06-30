from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")

def plot_target_distribution(df, target_column):

    plt.figure(figsize=(6, 5))

    ax = sns.countplot(
        data=df,
        x=target_column
    )

    plt.title("Target Distribution")
    plt.xlabel("Heart Disease")
    plt.ylabel("Count")

    for container in ax.containers:
        ax.bar_label(container)

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "target_distribution.png")

    plt.show()

def plot_correlation_heatmap(df):

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "correlation_heatmap.png")

    plt.show()

def plot_numerical_distributions(df):

    df.hist(
        figsize=(15, 12),
        bins=20
    )

    plt.tight_layout()

    plt.savefig(PLOT_DIR / "histograms.png")

    plt.show()

def plot_boxplots(df):

    numerical_columns = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak"
    ]

    for column in numerical_columns:

        plt.figure(figsize=(6, 4))

        sns.boxplot(
            x=df[column]
        )

        plt.title(f"{column} Boxplot")

        plt.tight_layout()

        plt.savefig(PLOT_DIR / f"{column}_boxplot.png")

        plt.show()

def plot_pairplot(df, target_column):

    sns.pairplot(
        df,
        hue=target_column
    )

    plt.savefig(PLOT_DIR / "pairplot.png")

    plt.show()

