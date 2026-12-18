# Synthetic cedent data (fictional names). Run: python src/data.py
from pathlib import Path

import numpy as np
import pandas as pd

FIRST = ["Northern", "Meridian", "Atlas", "Crown", "Pioneer", "Harbor", "Summit", "Orion",
         "Evergreen", "Sterling", "Unity", "Pacific", "Granite", "Beacon", "Falcon", "Cedar"]
LAST = ["Insurance", "Assurance", "General", "Mutual", "Indemnity", "Casualty", "Underwriters"]


def make_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    size = rng.choice(["small", "medium", "large"], n, p=[0.5, 0.35, 0.15])
    avg = pd.Series(size).map({"small": 1.0, "medium": 2.5, "large": 3.8})
    df = pd.DataFrame({
        "cedent_id": [f"C{i:04d}" for i in range(1, n + 1)],
        "size": size,
        "years_rel": rng.integers(1, 26, n),
        "premium_m": rng.lognormal(avg, 0.4).round(2),
        "price_chg": rng.normal(3, 5, n).round(2),
        "claim_days": rng.gamma(4, 12, n).round(),
        "comp_offer": rng.choice([0, 1], n, p=[0.7, 0.3]),
    })
    score = (-2.0 + 0.20 * (df.price_chg - 3) + 0.03 * (df.claim_days - 48)
             + 1.00 * df.comp_offer - 0.07 * (df.years_rel - 13))
    df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)

    # Realistic extras. Drawn AFTER churn, so churn and all earlier numbers stay the same.
    df["cedent_name"] = [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(n)]
    df["region"] = rng.choice(["Asia", "Europe", "North America", "Middle East", "Africa"], n,
                              p=[0.30, 0.25, 0.25, 0.12, 0.08])
    df["treaty_type"] = rng.choice(["Quota Share", "Excess of Loss", "Stop Loss"], n, p=[0.5, 0.35, 0.15])
    df["days_to_renewal"] = rng.integers(10, 366, n)
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "cedents.csv"
    out.parent.mkdir(exist_ok=True)
    df = make_data()
    df.to_csv(out, index=False)
    print(df.head())
    print("Rows:", len(df), "| Churn rate:", df.churn.mean().round(3))