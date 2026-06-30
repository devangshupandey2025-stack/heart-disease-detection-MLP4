import pandas as pd


def dataset_shape(df: pd.DataFrame) -> tuple[int, int]:
    return df.shape


def column_names(df: pd.DataFrame) -> list[str]:
    return df.columns.tolist()


def dataset_info(df: pd.DataFrame) -> None:
    df.info()


def statistical_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.describe()


def missing_values(df: pd.DataFrame) -> pd.Series:
    return df.isnull().sum()


def duplicate_rows(df: pd.DataFrame) -> int:
    return df.duplicated().sum()


def target_distribution(df: pd.DataFrame, target_column: str) -> pd.Series:
    return df[target_column].value_counts()


def explore_data(df: pd.DataFrame, target_column: str) -> None:

    rows, cols = dataset_shape(df)

    print("=" * 50)
    print("DATASET SHAPE")
    print("=" * 50)
    print(f"Rows    : {rows}")
    print(f"Columns : {cols}")

    print("\n" + "=" * 50)
    print("COLUMN NAMES")
    print("=" * 50)

    for index, column in enumerate(column_names(df), start=1):
        print(f"{index}. {column}")

    print("\n" + "=" * 50)
    print("DATASET INFO")
    print("=" * 50)
    dataset_info(df)

    print("\n" + "=" * 50)
    print("STATISTICAL SUMMARY")
    print("=" * 50)
    print(statistical_summary(df))

    print("\n" + "=" * 50)
    print("MISSING VALUES")
    print("=" * 50)

    missing = missing_values(df)
    print(missing)

    if missing.sum() == 0:
        print("\nNo missing values found.")

    print("\n" + "=" * 50)
    print("DUPLICATE ROWS")
    print("=" * 50)

    duplicates = duplicate_rows(df)
    print(f"Duplicate Rows : {duplicates}")

    print("\n" + "=" * 50)
    print("TARGET DISTRIBUTION")
    print("=" * 50)

    print(target_distribution(df, target_column))