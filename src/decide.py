# Step 5: probability + paisa -> decision
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MARGIN = 0.10       # churn par premium ka kitna hissa nuksaan
ACTION_COST = 0.2   # har flag kiye cedent par kharch (million)

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "cedents.csv")

num = ["years_rel", "premium_m", "price_chg", "claim_days", "comp_offer"]
cat = ["size"]
X, y = df[num + cat], df["churn"]

pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(), cat)])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])

# Out-of-fold probability: har cedent ki prediction ussi model se jisne use dekha nahi
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

loss = MARGIN * df["premium_m"]    # har cedent ke jaane ka nuksaan (million)
churned = y.values


def total_cost(flag, s):
    """flag = kise action diya. s = action kaam karne ki probability.
    Flag kiye hue churner bachte hain s ke chance se, baaki poora nuksaan."""
    lost = loss * churned * (1 - s * flag)
    return (lost + ACTION_COST * flag).sum()


rows = []
for s in [1.0, 0.7, 0.5, 0.3]:
    smart = (p * loss * s > ACTION_COST).values     # paise wala rule
    top = p > 0.3                                   # simple threshold wala rule
    rows.append({
        "success rate": s,
        "kuch nahi": total_cost(0 * churned, s),
        "sabko flag": total_cost(1 + 0 * churned, s),
        "threshold 0.3": total_cost(top, s),
        "paise wala rule": total_cost(smart, s),
        "flagged (rule)": int(smart.sum()),
    })

print(pd.DataFrame(rows).round(1).to_string(index=False))
print("\nCost million me hai. Kam = behtar.")