"""
End-to-end pipeline for the Clustering Comparison project. Runs two
independent analyses:
  1. K-Medoids clustering on customer data
  2. Agglomerative (Hierarchical) clustering on housing data

Both share the same preprocessing steps (deduplicate, encode, impute,
scale) but operate on separate datasets.
"""

import os

from src.data.load_data import load_hierarchical_data, load_kmedoids_data
from src.features.preprocessing import (
    encode_categorical_columns,
    get_column_types,
    impute_missing_values,
    remove_duplicates,
    scale_features,
)
from src.models.train_models import (
    compare_linkages,
    evaluate_clustering,
    run_hierarchical,
    run_kmedoids,
)
from src.utils.config import load_config


def _preprocess(df, impute_strategy: str):
    """Shared preprocessing: dedupe, encode, impute, scale."""
    df = remove_duplicates(df)
    num_cols, cat_cols = get_column_types(df)
    df = encode_categorical_columns(df, cat_cols)
    df = impute_missing_values(df, num_cols, strategy=impute_strategy)
    df = scale_features(df, num_cols)
    return df, num_cols


def run_kmedoids_pipeline(config: dict = None) -> dict:
    """
    Run the K-Medoids clustering analysis on the customer dataset.

    Args:
        config (dict, optional): Parsed config. Loads config/config.yaml
                                  if not provided.

    Returns:
        dict: {"df": clustered dataframe, "silhouette_score": float}
    """
    config = config or load_config()

    df = load_kmedoids_data(config["data"]["kmedoids_raw_path"])
    df, num_cols = _preprocess(df, config["preprocessing"]["impute_strategy"])

    kmedoids_cfg = config["kmedoids"]
    labels, _ = run_kmedoids(
        df[num_cols],
        n_clusters=kmedoids_cfg["n_clusters"],
        random_state=kmedoids_cfg["random_state"],
    )
    df["Cluster"] = labels
    score = evaluate_clustering(df[num_cols], labels)

    processed_path = config["data"]["kmedoids_processed_path"]
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)

    return {"df": df, "silhouette_score": score}


def run_hierarchical_pipeline(config: dict = None) -> dict:
    """
    Run the Hierarchical clustering analysis on the housing dataset, and
    compare multiple linkage methods.

    Args:
        config (dict, optional): Parsed config. Loads config/config.yaml
                                  if not provided.

    Returns:
        dict: {
            "df": clustered dataframe,
            "silhouette_score": float,
            "linkage_comparison": DataFrame of linkage -> silhouette_score,
        }
    """
    config = config or load_config()

    df = load_hierarchical_data(config["data"]["hierarchical_raw_path"])
    df, num_cols = _preprocess(df, config["preprocessing"]["impute_strategy"])

    hier_cfg = config["hierarchical"]
    labels, _ = run_hierarchical(
        df[num_cols],
        n_clusters=hier_cfg["n_clusters"],
        linkage=hier_cfg["linkage"],
    )
    df["Cluster"] = labels
    score = evaluate_clustering(df[num_cols], labels)

    linkage_comparison = compare_linkages(
        df[num_cols],
        n_clusters=hier_cfg["n_clusters"],
        linkages=hier_cfg["compare_linkages"],
    )

    processed_path = config["data"]["hierarchical_processed_path"]
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)

    return {"df": df, "silhouette_score": score, "linkage_comparison": linkage_comparison}
