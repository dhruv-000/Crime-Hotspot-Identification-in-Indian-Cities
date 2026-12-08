# Runs the data preparation, EDA, clustering, and PCA steps in order.
# Member: Dhruv Gosavi (AD3162)
# Run this file from the project folder before opening the dashboard.

from pathlib import Path

from src.data_cleaning import load_and_clean
from src.eda_analysis import run_eda
from src.clustering_pipeline import run_clustering
from src.pca_and_patrol import run_pca


ROOT = Path(__file__).resolve().parent


def main():
    raw_file = ROOT / "data" / "indian_crimes.csv"
    if not raw_file.exists():
        from src.generate_sample_data import make_sample_data
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        make_sample_data().to_csv(raw_file, index=False)
        print(f"Created sample input at {raw_file}")
    load_and_clean()
    run_eda()
    run_clustering()
    run_pca()
    print("Training pipeline finished")


if __name__ == "__main__":
    main()
