"""
Clustering model utilities: K-Medoids and Agglomerative (Hierarchical)
Clustering, with proper unsupervised evaluation via Silhouette Score.

IMPORTANT: clustering is unsupervised — there is no ground-truth label to
compute "accuracy" against. The Silhouette Score measures how well-
separated the clusters are (range -1 to 1, higher is better), and is the
correct metric here instead of classification metrics like accuracy.
"""

import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

try:
    from sklearn_extra.cluster import KMedoids
    KMEDOIDS_AVAILABLE = True
except ImportError:
    KMEDOIDS_AVAILABLE = False


def run_kmedoids(X: pd.DataFrame, n_clusters: int = 2, random_state: int = 0) -> tuple:
    """
    Fit a K-Medoids model and return cluster labels and the fitted model.

    Requires the `scikit-learn-extra` package. If it isn't installed (it
    can have installation issues on some environments/NumPy versions),
    raises a clear ImportError with instructions.

    Args:
        X (pd.DataFrame): Scaled feature matrix.
        n_clusters (int): Number of clusters.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: (labels ndarray, fitted KMedoids instance)

    Raises:
        ImportError: If scikit-learn-extra is not installed/importable.
    """
    if not KMEDOIDS_AVAILABLE:
        raise ImportError(
            "scikit-learn-extra is required for K-Medoids but could not be imported.\n"
            "Try: pip install scikit-learn-extra\n"
            "Note: on some setups this package has compatibility issues with "
            "NumPy 2.x — if so, try `pip install \"numpy<2\"` in a dedicated "
            "virtual environment for this project."
        )

    model = KMedoids(n_clusters=n_clusters, random_state=random_state)
    labels = model.fit_predict(X)
    return labels, model


def run_hierarchical(X: pd.DataFrame, n_clusters: int = 2, linkage: str = "single") -> tuple:
    """
    Fit an Agglomerative (Hierarchical) Clustering model and return
    cluster labels and the fitted model.

    Args:
        X (pd.DataFrame): Scaled feature matrix.
        n_clusters (int): Number of clusters.
        linkage (str): Linkage criterion ("single", "complete", "average", "ward").

    Returns:
        tuple: (labels ndarray, fitted AgglomerativeClustering instance)
    """
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(X)
    return labels, model


def evaluate_clustering(X: pd.DataFrame, labels) -> float:
    """
    Compute the Silhouette Score for a clustering result — the correct
    way to evaluate clustering quality without ground-truth labels.

    Returns None if there are fewer than 2 distinct clusters (silhouette
    score is undefined in that case).

    Args:
        X (pd.DataFrame): Scaled feature matrix used for clustering.
        labels: Cluster labels.

    Returns:
        float or None: Silhouette score, or None if undefined.
    """
    n_unique = len(set(labels))
    if n_unique < 2:
        return None
    return silhouette_score(X, labels)


def compare_linkages(X: pd.DataFrame, n_clusters: int = 2, linkages: list = None) -> pd.DataFrame:
    """
    Compare Agglomerative Clustering across multiple linkage criteria
    using the Silhouette Score.

    Args:
        X (pd.DataFrame): Scaled feature matrix.
        n_clusters (int): Number of clusters.
        linkages (list, optional): Linkage methods to compare.
                                    Defaults to ["single", "complete", "average", "ward"].

    Returns:
        pd.DataFrame: Rows = linkage method, column = silhouette_score,
                      sorted descending.
    """
    linkages = linkages or ["single", "complete", "average", "ward"]
    results = {}

    for linkage in linkages:
        labels, _ = run_hierarchical(X, n_clusters=n_clusters, linkage=linkage)
        results[linkage] = evaluate_clustering(X, labels)

    return pd.DataFrame.from_dict(results, orient="index", columns=["silhouette_score"]).sort_values(
        "silhouette_score", ascending=False
    )
