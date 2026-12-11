# Makes the main descriptive plots and a short dataset summary.
# Member: Vishwajeet Baing (AD3110)
# Figures are saved so they can also be used in the Streamlit app.

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]


def run_eda(data_path=None, plot_dir=None):
    data_path = Path(data_path or ROOT / "data" / "cleaned_crimes.csv")
    plot_dir = Path(plot_dir or ROOT / "outputs" / "plots")
    plot_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    sns.set_theme(style="whitegrid")

    print("Dataset summary")
    print(pd.DataFrame({"value": [len(df), df["City"].nunique(), df["crime_type"].nunique(),
                                  df["time_of_day"].nunique()]},
                       index=["incidents", "cities", "crime types", "time slots"]).to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    df["City"].value_counts().head(10).sort_values().plot.barh(ax=ax, color="#527da8")
    ax.set(title="Top cities by recorded incidents", xlabel="Incidents", ylabel="City")
    fig.tight_layout(); fig.savefig(plot_dir / "top_cities.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["Morning", "Afternoon", "Evening", "Late Night"]
    if "Unknown" in df["time_of_day"].values:
        order.append("Unknown")
    sns.countplot(data=df, x="time_of_day", order=[x for x in order if x in df.time_of_day.unique()], ax=ax)
    ax.set(title="Incidents by time of day", xlabel="Time of day", ylabel="Incidents")
    fig.tight_layout(); fig.savefig(plot_dir / "time_of_day.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    df["crime_type"].value_counts().head(10).sort_values().plot.barh(ax=ax, color="#ba7950")
    ax.set(title="Most common crime types", xlabel="Incidents", ylabel="Crime type")
    fig.tight_layout(); fig.savefig(plot_dir / "crime_types.png", dpi=150); plt.close(fig)

    table = pd.crosstab(df["City"], df["time_of_day"])
    order = [x for x in ["Morning", "Afternoon", "Evening", "Late Night"] if x in table.columns]
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(table[order].sort_values(by=order, ascending=False), cmap="YlOrRd", ax=ax)
    ax.set(title="City and time of day", xlabel="Time of day", ylabel="City")
    fig.tight_layout(); fig.savefig(plot_dir / "city_time_heatmap.png", dpi=150); plt.close(fig)
    print(f"EDA plots saved in {plot_dir}")
    return df


if __name__ == "__main__":
    run_eda()
