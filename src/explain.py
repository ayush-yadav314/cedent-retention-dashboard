# Step 6: har cedent ki wajah aur agla kadam
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MARGIN = 0.10        # churn par premium ka kitna hissa nuksaan
ACTION_COST = 0.2    # har action ka kharch (million)
SUCCESS = 0.7        # action kaam karne ki probability (assumption)

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "cedents.csv")

num = ["years_rel", "premium_m", "price_chg", "claim_days", "comp_offer"]
cat = ["size"]
X, y = df[num + cat], df["churn"]

pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(), cat)])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X, y)

p = model.predict_proba(X)[:, 1]

# --- Wajah: har feature ka yogdaan = scaled value x weight ---
Xt = model.named_steps["pre"].transform(X)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
names = [n.split("__")[1] for n in model.named_steps["pre"].get_feature_names_out()]
contrib = pd.DataFrame(Xt * model.named_steps["clf"].coef_[0], columns=names)

# Sirf wo features jo hamare control/baat-cheet ke hain
REASONS = {
    "price_chg": ("price badha", "Pricing review: discount ya better terms pesh karo"),
    "claim_days": ("claims me deri", "Pending claims fast-track karo"),
    "comp_offer": ("competitor ka offer", "Senior call: competitor ke offer ka jawab taiyar karo"),
    "years_rel": ("rishta naya hai", "Relationship-building meeting rakho"),
}

def top_reason(row):
    c = row[list(REASONS)].sort_values(ascending=False)
    c = c[c > 0]                       # sirf jo churn ki taraf dhakel rahe hain
    return list(c.index[:2])

reasons = contrib.apply(top_reason, axis=1)

out = df[["cedent_id", "size", "premium_m"]].copy()
out["churn_prob"] = p
out["exp_loss"] = p * MARGIN * df["premium_m"]
out["exp_saving"] = SUCCESS * out["exp_loss"] - ACTION_COST   # action ke baad ka faayda
out["reasons"] = reasons.apply(lambda r: " + ".join(REASONS[k][0] for k in r) or "-")
out["action"] = reasons.apply(lambda r: REASONS[r[0]][1] if r else "Regular follow-up")

top = out[out["exp_saving"] > 0].sort_values("exp_saving", ascending=False)
print(f"Action layak cedents: {len(top)} / {len(out)}  (success rate {SUCCESS})\n")
pd.set_option("display.width", 200, "display.max_colwidth", 60)
print(top.head(10).round(2).to_string(index=False))