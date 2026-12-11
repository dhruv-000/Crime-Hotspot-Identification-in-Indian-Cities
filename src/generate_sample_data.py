# Creates a small Indian city crime dataset for trying the project.
# Member: Krishna Bhedage (AD3119)
# The patterns are synthetic and are only for a college demonstration.

from pathlib import Path

import numpy as np
import pandas as pd


def make_sample_data(rows=3000, seed=19):
    rng = np.random.default_rng(seed)
    cities = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata",
              "Pune", "Jaipur", "Lucknow", "Ahmedabad", "Surat", "Indore",
              "Patna", "Nagpur", "Bhopal"]
    city_weights = np.array([1.25, 1.3, 1.1, 0.95, 0.9, 0.9, 0.85, 0.72,
                             0.72, 0.78, 0.68, 0.62, 0.58, 0.6, 0.56])
    city_weights /= city_weights.sum()
    crimes = ["Theft", "Robbery", "Assault", "Burglary", "Fraud", "Cyber Crime",
              "Vehicle Theft", "Vandalism"]
    crime_weights = [0.22, 0.12, 0.15, 0.14, 0.12, 0.11, 0.09, 0.05]
    city = rng.choice(cities, rows, p=city_weights)
    crime = rng.choice(crimes, rows, p=crime_weights)
    hour = np.empty(rows, dtype=int)
    for i, (c, kind) in enumerate(zip(city, crime)):
        if kind in ("Theft", "Robbery", "Burglary", "Vehicle Theft") and c in ("Mumbai", "Delhi", "Bengaluru"):
            hour[i] = rng.choice([21, 22, 23, 0, 1, 2, 3], p=[.14, .17, .17, .16, .15, .12, .09])
        elif kind in ("Fraud", "Cyber Crime"):
            hour[i] = int(np.clip(rng.normal(13, 3.2), 8, 20))
        else:
            hour[i] = rng.integers(6, 24)
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, rows), unit="D")
    weapon = rng.choice(["None", "Knife", "Firearm", "Blunt object", "Unknown"], rows,
                        p=[.5, .14, .05, .13, .18])
    domain_map = {
        "Assault": "Violent Crime",
        "Robbery": "Violent Crime",
        "Kidnapping": "Violent Crime",
        "Theft": "Property Crime",
        "Burglary": "Property Crime",
        "Vehicle Theft": "Property Crime",
        "Vandalism": "Property Crime",
        "Fraud": "Financial/Cyber Crime",
        "Cyber Crime": "Financial/Cyber Crime",
    }
    data = pd.DataFrame({
        "City": city,
        "Date of Occurrence": dates.strftime("%d-%m-%Y"),
        "Time of Occurrence": [f"{h:02d}:{rng.integers(0, 60):02d}" for h in hour],
        "Crime Description": crime,
        "Crime Domain": pd.Series(crime).map(domain_map).to_numpy(),
        "Weapon Used": weapon,
        "Victim Age": rng.integers(14, 81, rows),
        "Victim Gender": rng.choice(["Male", "Female", "Other"], rows, p=[.55, .43, .02]),
    })
    # A few blanks make the cleaning step visible in the demo.
    for col in ("Weapon Used", "Victim Gender"):
        data.loc[rng.choice(rows, 12, replace=False), col] = np.nan
    return data


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "indian_crimes.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_sample_data().to_csv(out, index=False)
    print(f"Created {out} with 3000 sample incidents")
