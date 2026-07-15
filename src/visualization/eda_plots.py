"""
Visualization utilities for the Clustering Comparison project.
"""

import matplotlib.pyplot as plt
import pandas as pd
import scipy.cluster.hierarchy as sch


def plot_histograms(df: pd.DataFrame, num_cols: list, title: str, save_path: str = None) -> None:
    """
    Plot histograms for the given numeric columns.

    Args:
        df (pd.DataFrame): Input dataframe.
        num_cols (list): Numeric column names to plot.
        title (str): Suptitle for the figure.
        save_path (str, optional): If provided, save the figure to this path.
    """
    df[num_cols].hist(figsize=(8, 6))
    plt.suptitle(title)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_dendrogram(X: pd.DataFrame, method: str = "single", save_path: str = None) -> None:
    """
    Plot a dendrogram for hierarchical clustering — this is the standard
    way to visually decide how many clusters to cut the tree into,
    something the original analysis skipped by hardcoding n_clusters=2.

    Args:
        X (pd.DataFrame): Scaled feature matrix.
        method (str): Linkage method (e.g. "single", "complete", "average", "ward").
        save_path (str, optional): If provided, save the figure to this path.
    """
    plt.figure(figsize=(10, 6))
    linkage_matrix = sch.linkage(X, method=method)
    sch.dendrogram(linkage_matrix)
    plt.title(f"Dendrogram ({method} linkage)")
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_cluster_scatter(df: pd.DataFrame, x: str, y: str, cluster_col: str, title: str, save_path: str = None) -> None:
    """
    Scatter plot of two features, colored by cluster assignment.

    Args:
        df (pd.DataFrame): Dataframe including the cluster label column.
        x (str): Column name for the x-axis.
        y (str): Column name for the y-axis.
        cluster_col (str): Column name containing cluster labels.
        title (str): Plot title.
        save_path (str, optional): If provided, save the figure to this path.
    """
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(df[x], df[y], c=df[cluster_col], cmap="viridis", s=100, edgecolor="black")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(title)
    plt.colorbar(scatter, label="Cluster")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
