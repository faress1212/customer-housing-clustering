"""
Preprocessing utilities shared by both clustering pipelines: duplicate
removal, categorical encoding, missing-value imputation, and scaling.
"""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop exact duplicate rows.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        pd.DataFrame: Dataframe with duplicates removed.
    """
    return df.drop_duplicates().reset_index(drop=True)


def get_column_types(df: pd.DataFrame) -> tuple:
    """
    Split column names into numeric and categorical groups.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        tuple: (numeric_columns list, categorical_columns list)
    """
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    return num_cols, cat_cols


def encode_categorical_columns(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    """
    Label-encode the given categorical columns in place.

    Args:
        df (pd.DataFrame): Input dataframe.
        cat_cols (list): Categorical column names to encode.

    Returns:
        pd.DataFrame: Dataframe with categorical columns label-encoded.
    """
    df = df.copy()
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    return df


def impute_missing_values(df: pd.DataFrame, num_cols: list, strategy: str = "mean") -> pd.DataFrame:
    """
    Fill missing values in numeric columns using the given strategy.

    Args:
        df (pd.DataFrame): Input dataframe.
        num_cols (list): Numeric column names to impute.
        strategy (str): Imputation strategy ("mean", "median", etc).

    Returns:
        pd.DataFrame: Dataframe with missing numeric values imputed.
    """
    df = df.copy()
    imputer = SimpleImputer(strategy=strategy)
    df[num_cols] = imputer.fit_transform(df[num_cols])
    return df


def scale_features(df: pd.DataFrame, num_cols: list) -> pd.DataFrame:
    """
    Standardize the given numeric columns.

    Args:
        df (pd.DataFrame): Input dataframe.
        num_cols (list): Numeric column names to scale.

    Returns:
        pd.DataFrame: Dataframe with numeric columns standardized.
    """
    df = df.copy()
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    return df
