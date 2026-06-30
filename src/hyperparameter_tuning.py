from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV


def tune_random_forest(X_train, y_train):
    

    param_grid = {
        "n_estimators": [50, 100, 200, 300],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"]
    }

    random_forest = RandomForestClassifier(
        random_state=42
    )

    random_search = RandomizedSearchCV(
        estimator=random_forest,
        param_distributions=param_grid,
        n_iter=20,
        scoring="accuracy",
        cv=5,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    random_search.fit(X_train, y_train)

    return (
        random_search.best_estimator_,
        random_search.best_params_,
        random_search.best_score_
    )