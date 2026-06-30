from sklearn.model_selection import train_test_split

def remove_duplicates(df):
    df = df.drop_duplicates()
    return df

def split_features_target(df, target_column):
    y = df[target_column]
    X = df.drop(columns = [target_column])
    return X, y

def train_test_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    return X_train, X_test, y_train, y_test
