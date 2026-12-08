# Encodes the incident features and fits the K-Means clustering pipeline.
# Member: Abhishek Dawalbaje (AD3139)
# The selected k is the strongest silhouette result among the tested values.

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from joblib import dump
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL = ["City", "time_of_day", "crime_type"]
NUMERIC = ["hour_sin", "hour_cos"]


def make_pipeline(k):
    transform = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("clock", StandardScaler(), NUMERIC),
    ])
    return Pipeline([("preprocessor", transform),
                     ("kmeans", KMeans(n_clusters=k, random_state=42, n_init=10))])


def run_clustering(data_path=None, output_path=None, model_path=None, plot_path=None):
    data_path = Path(data_path or ROOT / "data" / "cleaned_crimes.csv")
    output_path = Path(output_path or ROOT / "data" / "clustered_crimes.csv")
    model_path = Path(model_path or ROOT / "models" / "kmeans_pipeline.joblib")
    plot_path = Path(plot_path or ROOT / "outputs" / "plots" / "elbow_silhouette.png")
    df = pd.read_csv(data_path)
    features = df[CATEGORICAL + NUMERIC].fillna("Unknown")
    max_k = min(10, len(df) - 1)
    ks = list(range(2, max_k + 1))
    wcss, sil_scores = [], []
    for k in ks:
        pipe = make_pipeline(k)
        pipe.fit(features)
        encoded = pipe.named_steps["preprocessor"].transform(features)
        labels = pipe.named_steps["kmeans"].labels_
        wcss.append(pipe.named_steps["kmeans"].inertia_)
        sil_scores.append(silhouette_score(encoded, labels, sample_size=min(1500, len(df)),
                                           random_state=42))
    best_k = ks[int(pd.Series(sil_scores).idxmax())]
    print("k  WCSS       Silhouette")
    for k, inertia, score in zip(ks, wcss, sil_scores):
        print(f"{k:<2} {inertia:10.1f} {score:10.3f}")
    print(f"Chosen k: {best_k}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ks, wcss, marker="o"); axes[0].set(title="Elbow method", xlabel="k", ylabel="WCSS / inertia")
    axes[1].plot(ks, sil_scores, marker="o", color="#ba7950")
    axes[1].set(title="Silhouette scores", xlabel="k", ylabel="Score")
    fig.tight_layout(); plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150); plt.close(fig)

    final_pipe = make_pipeline(best_k)
    df["cluster"] = final_pipe.fit_predict(features)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    dump(final_pipe, model_path)
    print(f"Cluster sizes: {df['cluster'].value_counts().sort_index().to_dict()}")
    print(f"Saved model to {model_path}")
    return df, final_pipe, best_k, pd.DataFrame({"k": ks, "wcss": wcss, "silhouette": sil_scores})


if __name__ == "__main__":
    run_clustering()
