# Runs the data preparation, EDA, clustering, and PCA steps in order.
# Member: Dhruv Gosavi (AD3162)
# Run this file from the project folder before opening the dashboard.

from src.data_cleaning import load_and_clean
from src.eda_analysis import run_eda
from src.clustering_pipeline import run_clustering
from src.pca_and_patrol import run_pca


def main():
    load_and_clean()
    run_eda()
    run_clustering()
    run_pca()
    print("Training pipeline finished")


if __name__ == "__main__":
    main()
