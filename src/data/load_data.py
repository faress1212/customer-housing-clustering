"""
Data loading utilities for the Clustering Comparison project
(K-Medoids on customer data, Hierarchical Clustering on housing data).
"""

import os

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")


def load_kmedoids_data(path: str = None) -> pd.DataFrame:
    """
    Load the customer dataset used for K-Medoids clustering.

    Columns: Age, Salary, Gender, Category, SpendingScore.

    Args:
        path (str, optional): Path to kmedoids_data.csv. Defaults to
                               data/raw/kmedoids_data.csv.

    Returns:
        pd.DataFrame: Raw customer dataframe.
    """
    path = path or os.path.join(DATA_DIR, "kmedoids_data.csv")
    return pd.read_csv(path)


def load_hierarchical_data(path: str = None) -> pd.DataFrame:
    """
    Load the housing dataset used for Hierarchical clustering.

    Columns: AreaSize, Rooms, Style, Location, Price.

    Args:
        path (str, optional): Path to hierarchical_data.csv. Defaults to
                               data/raw/hierarchical_data.csv.

    Returns:
        pd.DataFrame: Raw housing dataframe.
    """
    path = path or os.path.join(DATA_DIR, "hierarchical_data.csv")
    return pd.read_csv(path)
