# Dashboard ke liye reusable functions: train, score, wajah, action
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
NUM = ["years_rel", "premium_m", "price_chg", "claim_days", "comp_offer"]
CAT = ["size"]
FEATURES = NUM + CAT

# feature -> (wajah ka naam, action)
REASONS = {
    "price_chg": ("price badha", "Pricing review: discount ya better terms pesh karo"),
    "claim_days": ("claims me deri", "Pending claims fast-track karo"),
    "comp_offer": ("competitor ka offer", "Senior call: competitor ke offer ka jawab taiyar karo"),
    "years_rel": ("rishta naya hai", "Relationship-building meeting rakho"),
}


def load_history(path=None):
    path = Path(path) if path else ROOT / "data" / "cedents.csv"
    if not path.exists():                     # file na ho to nakli data khud bana lo
        from src.data import make_data
        path.parent.mkdir(exist_ok=True)
        make_data().to_csv(path, index=False)
    return pd.read_csv(path)


def train(history):
    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
    return model.fit(history[FEATURES], history["churn"])


def score(model, df, margin, cost, success):
    """Har cedent ki probability, expected loss, expected saving, wajah aur action."""
    X = df[FEATURES]
    pre = model.named_steps["pre"]
    p = model.predict_proba(X)[:, 1]

    Xt = pre.transform(X)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    names = [n.split("__")[1] for n in pre.get_feature_names_out()]
    contrib = pd.DataFrame(Xt * model.named_steps["clf"].coef_[0], columns=names)

    def top(row):
        c = row[list(REASONS)].sort_values(ascending=False)
        return list(c[c > 0].index[:2])

    reasons = contrib.apply(top, axis=1)

    out = df[["cedent_id", "size", "premium_m"]].copy()
    out["churn_prob"] = p
    out["exp_loss"] = p * margin * df["premium_m"]
    out["exp_saving"] = success * out["exp_loss"] - cost
    out["reasons"] = reasons.apply(lambda r: " + ".join(REASONS[k][0] for k in r) or "-")
    out["action"] = reasons.apply(lambda r: REASONS[r[0]][1] if r else "Regular follow-up")
    return out