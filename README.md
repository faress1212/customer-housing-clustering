# Clustering Comparison: K-Medoids vs. Hierarchical Clustering 🔗

Two independent clustering analyses on small, separate datasets: **K-Medoids** on customer data, and **Agglomerative (Hierarchical) Clustering** on housing data — with proper unsupervised evaluation via the Silhouette Score.

## Project Overview

- Data cleaning (duplicates, missing values) on two small datasets
- Categorical encoding and feature scaling
- K-Medoids clustering on customer demographics/spending data
- Hierarchical clustering on housing data, with a dendrogram to justify the cluster count
- **Comparing 4 linkage methods** (single, complete, average, ward) instead of assuming one is best
- Evaluation via Silhouette Score — the statistically correct metric for unsupervised clustering

## Project Structure

```
clustering-comparison/
├── config/
│   └── config.yaml             # Paths, clustering hyperparameters
├── data/
│   ├── raw/
│   │   ├── kmedoids_data.csv       # Included — small, self-contained dataset
│   │   └── hierarchical_data.csv   # Included — small, self-contained dataset
│   └── processed/                # Cleaned data saved here after running the pipeline
├── notebooks/
│   └── clustering_comparison.ipynb   # Full walkthrough notebook
├── src/
│   ├── data/
│   │   └── load_data.py         # Data loading for both datasets
│   ├── features/
│   │   └── preprocessing.py     # Cleaning, encoding, imputation, scaling
│   ├── models/
│   │   └── train_models.py      # K-Medoids, Hierarchical & evaluation
│   ├── visualization/
│   │   └── eda_plots.py         # Histograms, dendrogram, cluster scatter plots
│   ├── utils/
│   │   └── config.py            # Config loader
│   └── pipeline.py              # Chains all steps together
├── reports/
│   └── figures/                 # Saved plots
├── main.py                      # Runs both pipelines end-to-end
├── requirements.txt
└── README.md
```

## Datasets

Two small, included datasets (no download needed):

**`kmedoids_data.csv`** (customer data):
| Column | Description |
|---|---|
| Age, Salary | Numeric customer attributes |
| Gender, Category | Categorical attributes |
| SpendingScore | Numeric spending measure |

**`hierarchical_data.csv`** (housing data):
| Column | Description |
|---|---|
| AreaSize, Rooms, Price | Numeric property attributes |
| Style, Location | Categorical attributes |

Both datasets intentionally include a duplicate row and a few missing values, exercised by the cleaning steps.

## A Note on Evaluation

The original analysis computed an "accuracy" score by comparing the cluster labels to **themselves**, which always returns 100% regardless of clustering quality — clustering is unsupervised, so there's no independent ground-truth label to validate against. This project uses the **Silhouette Score** instead: a proper, self-contained measure of how well-separated the clusters are (range -1 to 1, higher is better).

## A Note on scikit-learn-extra (K-Medoids)

`scikit-learn-extra` (which provides `KMedoids`) can have installation/compatibility issues on some setups — notably with NumPy 2.x. If `pip install scikit-learn-extra` fails to import correctly, try installing it in a dedicated virtual environment with `numpy<2`, or check the package's GitHub issues for the latest compatibility notes.

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/faress1212/clustering-comparison.git
cd clustering-comparison
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline
```bash
python main.py
```
This runs both analyses and prints Silhouette Scores for each.

Or explore the full analysis interactively:
```bash
jupyter notebook notebooks/clustering_comparison.ipynb
```

## Key Takeaways

- **`single` linkage is the weakest choice** for the housing dataset — `complete` and `ward` linkage produce noticeably better-separated clusters. `single` linkage is prone to "chaining" (linking clusters through a sequence of close points), which can produce elongated, less meaningful clusters.
- A dendrogram is the standard way to justify a choice of cluster count, rather than hardcoding a number.
- Silhouette Score, not accuracy, is the right lens for judging unsupervised clustering results.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn, scikit-learn-extra (KMedoids)
- SciPy (dendrogram)
- Matplotlib

## License

This project is open source and available under the [MIT License](LICENSE).
