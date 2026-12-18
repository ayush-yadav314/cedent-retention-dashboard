# Step 1: synthetic cedent data banana
from pathlib import Path

import numpy as np
import pandas as pd


def make_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)  # seed fixed: har baar same data

    # 1. Features: renewal se pehle jo jaankari hamare paas hoti hai
    size = rng.choice(["small", "medium", "large"], n, p=[0.5, 0.35, 0.15])
    avg = pd.Series(size).map({"small": 1.0, "medium": 2.5, "large": 3.8})

    df = pd.DataFrame({
        "cedent_id": [f"C{i:04d}" for i in range(1, n + 1)],
        "size": size,
        "years_rel": rng.integers(1, 26, n),               # rishte ke saal
        "premium_m": rng.lognormal(avg, 0.4).round(2),     # premium (million)
        "price_chg": rng.normal(3, 5, n).round(2),         # price change %
        "claim_days": rng.gamma(4, 12, n).round(),         # claim settle hone ke din
        "comp_offer": rng.choice([0, 1], n, p=[0.7, 0.3]), # competitor ka offer
    })

    # 2. Risk score: plus = khatra badhta hai, minus = ghatta hai
    score = (-2.0
             + 0.20 * (df.price_chg - 3)
             + 0.03 * (df.claim_days - 48)
             + 1.00 * df.comp_offer
             - 0.07 * (df.years_rel - 13))

    # 3. Score -> probability -> 0/1
    prob = 1 / (1 + np.exp(-score))
    df["churn"] = (rng.random(n) < prob).astype(int)
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "cedents.csv"
    df = make_data()
    df.to_csv(out, index=False)
    print(df.head())
    print("Rows:", len(df), "| Churn rate:", df.churn.mean().round(3))
    print("Saved:", out)