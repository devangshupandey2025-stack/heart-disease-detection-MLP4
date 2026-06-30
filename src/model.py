from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def train_logistic_regression(X_train, y_train):
    logistic_model = LogisticRegression(
        random_state=42,
        max_iter=1000
    )
    logistic_model.fit(X_train, y_train)
    return logistic_model

def train_decision_tree(X_train, y_train):
    decision_tree_model = DecisionTreeClassifier(
        random_state=42
    )
    decision_tree_model.fit(X_train, y_train)
    return decision_tree_model
    

def train_random_forest(X_train, y_train):
    random_forest_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    random_forest_model.fit(X_train, y_train)
    return random_forest_model
    