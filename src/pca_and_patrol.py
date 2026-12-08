# Projects clusters into two dimensions and builds patrol summaries.
# Member: Himanshu Badole (AD3108)
# Priority uses cluster size and late night share as a simple planning cue.

from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
from joblib import dump, load
from sklearn.decomposition import PCA


ROOT = Path(__file__).resolve().parents[1]


def allocate_patrol_units(cluster_summary_df, total_vans):
    summary = cluster_summary_df.copy()
    weights = summary["crime_count"] * summary["risk_weight"]
    if weights.sum() == 0:
        summary["recommended_vans"] = 0
        return summary
    exact = weights / weights.sum() * int(total_vans)
    summary["recommended_vans"] = exact.astype(int)
    # Give leftover vans to the largest fractional shares to keep the total exact.
    leftover = int(total_vans) - int(summary["recommended_vans"].sum())
    for idx in (exact - exact.astype(int)).sort_values(ascending=False).index[:leftover]:
        summary.loc[idx, "recommended_vans"] += 1
    return summary


def build_profiles(df):
    rows = []
    for cluster, group in df.groupby("cluster"):
        rows.append({
            "cluster": int(cluster), "crime_count": int(len(group)),
            "dominant_time": str(group["time_of_day"].mode().iloc[0]),
            "dominant_crime": str(group["crime_type"].mode().iloc[0]),
            "top_cities": group["City"].value_counts().head(3).index.tolist(),
            "late_night_share": float((group["time_of_day"] == "Late Night").mean()),
        })
    profiles = pd.DataFrame(rows)
    # Rank observed volume, with a small bonus for clusters active late at night.
    profiles["priority_score"] = profiles["crime_count"] * (1 + profiles["late_night_share"])
    order = profiles.sort_values("priority_score", ascending=False).index.tolist()
    tiers = ["High Patrol Priority", "Medium Patrol Priority", "Low Patrol Priority"]
    profiles["risk_tier"] = "Low Patrol Priority"
    for rank, idx in enumerate(order):
        profiles.loc[idx, "risk_tier"] = tiers[min(rank, 2)]
    profiles["risk_weight"] = profiles["risk_tier"].map({"High Patrol Priority": 3,
                                      "Medium Patrol Priority": 2, "Low Patrol Priority": 1})
    return profiles


def run_pca(data_path=None, model_path=None, pca_path=None, plot_path=None, profile_path=None):
    data_path = Path(data_path or ROOT / "data" / "clustered_crimes.csv")
    model_path = Path(model_path or ROOT / "models" / "kmeans_pipeline.joblib")
    pca_path = Path(pca_path or ROOT / "models" / "pca_model.joblib")
    plot_path = Path(plot_path or ROOT / "outputs" / "plots" / "pca_clusters.png")
    profile_path = Path(profile_path or ROOT / "models" / "cluster_profiles.json")
    df = pd.read_csv(data_path)
    pipe = load(model_path)
    feature_cols = ["City", "time_of_day", "crime_type", "hour_sin", "hour_cos"]
    matrix = pipe.named_steps["preprocessor"].transform(df[feature_cols].fillna("Unknown"))
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(matrix.toarray() if hasattr(matrix, "toarray") else matrix)
    df["pca_1"], df["pca_2"] = coords[:, 0], coords[:, 1]
    dump(pca, pca_path)
    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster, group in df.groupby("cluster"):
        ax.scatter(group.pca_1, group.pca_2, s=12, alpha=.55, label=f"Cluster {cluster}")
    ax.set(title="Crime clusters in two PCA dimensions", xlabel="PCA 1", ylabel="PCA 2")
    ax.legend(); fig.tight_layout(); plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150); plt.close(fig)

    profiles = build_profiles(df)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(profiles.to_json(orient="records", indent=2), encoding="utf-8")
    df.to_csv(data_path, index=False)
    print("Cluster profiles:")
    print(profiles[["cluster", "crime_count", "risk_tier", "dominant_time", "dominant_crime"]].to_string(index=False))
    return df, profiles


if __name__ == "__main__":
    run_pca()
