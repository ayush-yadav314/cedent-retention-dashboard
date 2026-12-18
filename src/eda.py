# Step 2: data samajhna
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "cedents.csv")

print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Overall churn rate:", df.churn.mean().round(3))

# Numeric features ko 4 barabar groups (quartile) me baantte hain
groups = {
    "size": df["size"],
    "comp_offer": df["comp_offer"],
    "years_rel": pd.qcut(df["years_rel"], 4, duplicates="drop"),
    "price_chg": pd.qcut(df["price_chg"], 4),
    "claim_days": pd.qcut(df["claim_days"], 4),
}

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, (name, g) in zip(axes.flat, groups.items()):
    rate = df.groupby(g, observed=True)["churn"].mean()
    print(f"\nChurn rate by {name}:\n{rate.round(3)}")
    rate.plot.bar(ax=ax, color="steelblue")
    ax.set_title(name)
    ax.set_ylabel("churn rate")
    ax.axhline(df.churn.mean(), color="red", linestyle="--")
    ax.tick_params(axis="x", rotation=30)

axes.flat[-1].axis("off")
plt.tight_layout()
plt.savefig(ROOT / "reports" / "eda_churn_rates.png", dpi=120)
print("\nSaved: reports/eda_churn_rates.png")