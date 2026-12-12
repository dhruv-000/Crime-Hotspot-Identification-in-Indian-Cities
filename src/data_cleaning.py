# Cleans the raw crime file and adds useful time features.
# Member: Krishna Bhedage (AD3119)
# Missing categories are kept as Unknown so records stay usable.

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_and_clean(input_path=None, output_path=None):
    input_path = Path(input_path or ROOT / "data" / "crime_dataset_india.csv")
    output_path = Path(output_path or ROOT / "data" / "cleaned_crimes.csv")
    df = pd.read_csv(input_path)
    required = ["City", "Date of Occurrence", "Time of Occurrence", "Crime Description"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    df = df.drop_duplicates().copy()
    df["City"] = df["City"].fillna("Unknown").astype(str).str.strip().str.title()
    df["crime_type"] = df["Crime Description"].fillna("Unknown").astype(str).str.strip().str.title()
    date_text = df["Date of Occurrence"].astype(str)
    df["date"] = pd.to_datetime(date_text, format="%m-%d-%Y %H:%M", errors="coerce")
    # The supplied dataset stores occurrence times with a date and minutes.
    time_text = df["Time of Occurrence"].astype(str).str.extract(r"(\d{1,2}:\d{2})$")[0]
    times = pd.to_datetime(time_text, format="%H:%M", errors="coerce")
    missing_time = times.isna()
    df["hour"] = times.dt.hour
    # A missing or malformed time is marked Unknown and encoded as hour zero.
    df["hour"] = df["hour"].fillna(0).astype(int)
    df["time_of_day"] = pd.cut(df["hour"], bins=[-1, 5, 11, 17, 23],
                                labels=["Late Night", "Morning", "Afternoon", "Evening"])
    df["time_of_day"] = df["time_of_day"].astype(str)
    df["time_of_day"] = df["time_of_day"].replace("nan", "Unknown")
    df.loc[missing_time, "time_of_day"] = "Unknown"
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    for col in ("Crime Domain", "Weapon Used", "Victim Gender"):
        if col not in df:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
    if "Victim Age" not in df:
        df["Victim Age"] = np.nan
    df["Victim Age"] = pd.to_numeric(df["Victim Age"], errors="coerce")
    df["Victim Age"] = df["Victim Age"].fillna(df["Victim Age"].median())
    if pd.isna(df["Victim Age"].median()):
        df["Victim Age"] = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Clean rows: {len(df)}")
    print(f"Cities: {df['City'].nunique()}, crime types: {df['crime_type'].nunique()}")
    print(f"Saved cleaned data to {output_path}")
    return df


if __name__ == "__main__":
    load_and_clean()
