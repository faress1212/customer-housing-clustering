"""
Entry point for the Clustering Comparison project.

Run with:
    python main.py

Runs both clustering analyses (K-Medoids on customer data, Hierarchical
on housing data) using config/config.yaml for paths and hyperparameters.
"""

from src.pipeline import run_hierarchical_pipeline, run_kmedoids_pipeline
from src.utils.config import load_config


def main():
    config = load_config()

    print("=" * 50)
    print("K-Medoids Clustering (Customer Data)")
    print("=" * 50)
    kmedoids_output = run_kmedoids_pipeline(config)
    print(kmedoids_output["df"].head())
    print(f"\nSilhouette Score: {kmedoids_output['silhouette_score']:.4f}")

    print("\n" + "=" * 50)
    print("Hierarchical Clustering (Housing Data)")
    print("=" * 50)
    hier_output = run_hierarchical_pipeline(config)
    print(hier_output["df"].head())
    print(f"\nSilhouette Score ({config['hierarchical']['linkage']} linkage): "
          f"{hier_output['silhouette_score']:.4f}")

    print("\nLinkage method comparison (by Silhouette Score):")
    print(hier_output["linkage_comparison"].round(4))


if __name__ == "__main__":
    main()
