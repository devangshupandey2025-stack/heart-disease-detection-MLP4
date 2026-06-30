from src.download_data import download_dataset
from src.data_loader import load_data
from src.exploration import explore_data
from src.visualization import (
    plot_target_distribution,
    plot_correlation_heatmap,
    plot_numerical_distributions,
    plot_boxplots,
    plot_pairplot,
)
from src.preprocessing import (
    remove_duplicates,
    split_features_target,
    train_test_data,
)
from src.model import (
    train_logistic_regression,
    train_decision_tree,
    train_random_forest,
)

from src.evaluation import (
    evaluate_model,
    display_classification_report,
    plot_confusion_matrix,
    compare_models,
)

from src.feature_importance import (
    plot_feature_importance,
    top_features
)
from src.hyperparameter_tuning import tune_random_forest
from src.save_model import save_model

def main():

    print("=" * 60)
    print("HEART DISEASE PREDICTION PIPELINE")
    print("=" * 60)

    # ----------------------------------------
    # Phase 1 : Download Dataset
    # ----------------------------------------
    download_dataset()

    # ----------------------------------------
    # Phase 2 : Load Dataset
    # ----------------------------------------
    df = load_data()

    # ----------------------------------------
    # Phase 3 : Exploratory Data Analysis
    # ----------------------------------------
    explore_data(df, "target")

    # ----------------------------------------
    # Phase 4 : Visualizations
    # ----------------------------------------
    plot_target_distribution(df, "target")
    plot_correlation_heatmap(df)
    plot_numerical_distributions(df)
    plot_boxplots(df)
    plot_pairplot(df, "target")

    # ----------------------------------------
    # Phase 5 : Data Preprocessing
    # ----------------------------------------
    df = remove_duplicates(df)

    X, y = split_features_target(df, "target")

    X_train, X_test, y_train, y_test = train_test_data(X, y)

    print("\n Data preprocessing completed successfully.")

    # ----------------------------------------
    # Phase 6 : Model Training
    # ----------------------------------------
    logistic_model = train_logistic_regression(X_train, y_train)

    decision_tree_model = train_decision_tree(X_train, y_train)

    random_forest_model = train_random_forest(X_train, y_train)

    print(" Logistic Regression trained successfully.")
    print(" Decision Tree trained successfully.")
    print(" Random Forest trained successfully.")

    print("\n Model training completed successfully.")

    # ----------------------------------------
    # Phase 7 : Model Evaluation
    # ----------------------------------------

    logistic_results = evaluate_model(
        logistic_model,
        X_test,
        y_test
    )

    decision_tree_results = evaluate_model(
        decision_tree_model,
        X_test,
        y_test
    )

    random_forest_results = evaluate_model(
        random_forest_model,
        X_test,
        y_test
    )

    compare_models({
        "Logistic Regression": logistic_results,
        "Decision Tree": decision_tree_results,
        "Random Forest": random_forest_results,
    })

    print("\nClassification Report - Logistic Regression")
    display_classification_report(
        logistic_model,
        X_test,
        y_test
    )

    print("\nClassification Report - Decision Tree")
    display_classification_report(
        decision_tree_model,
        X_test,
        y_test
    )

    print("\nClassification Report - Random Forest")
    display_classification_report(
        random_forest_model,
        X_test,
        y_test
    )

    plot_confusion_matrix(
        logistic_model,
        X_test,
        y_test,
        "Logistic Regression"
    )

    plot_confusion_matrix(
        decision_tree_model,
        X_test,
        y_test,
        "Decision Tree"
    )

    plot_confusion_matrix(
        random_forest_model,
        X_test,
        y_test,
        "Random Forest"
    )

    print("\n" + "=" * 70)
    print("TOP 10 IMPORTANT FEATURES")
    print("=" * 70)

    print(
        top_features(
            random_forest_model,
            X.columns
        )
    )

    plot_feature_importance(
        random_forest_model,
        X.columns
    )
    # ----------------------------------------
    # Phase 8 : Hyperparameter Tuning
    # ----------------------------------------

    best_model, best_params, best_score = tune_random_forest(
        X_train,
        y_train
    )

    print("\n" + "=" * 70)
    print("BEST HYPERPARAMETERS")
    print("=" * 70)

    for key, value in best_params.items():
        print(f"{key}: {value}")

    print(f"\nCross Validation Accuracy : {best_score:.4f}")
    # ----------------------------------------
    # Phase 9 : Save Best Model
    # ----------------------------------------

    save_model(
        best_model,
        "best_random_forest"
    )


if __name__ == "__main__":
    main()