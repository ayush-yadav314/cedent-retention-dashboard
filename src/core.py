# Reusable functions for the dashboard: train, explain, score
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

# feature -> (reason shown to the user, recommended action)
REASONS = {
    "price_chg": ("Price increase", "Pricing review: offer better terms or a discount"),
    "claim_days": ("Slow claims settlement", "Fast-track pending claims"),
    "comp_offer": ("Competitor offer", "Senior call: prepare a response to the competitor offer"),
    "years_rel": ("Short relationship", "Relationship-building meeting"),
}
LABELS = {"years_rel": "Years with us", "premium_m": "Premium size", "price_chg": "Price change",
          "claim_days": "Claim settlement time", "comp_offer": "Competitor offer", "size": "Cedent size"}
OPTIONAL_DEFAULTS = {"region": "-", "treaty_type": "-", "days_to_renewal": 365}


def load_history(path=None):
    path = Path(path) if path else ROOT / "data" / "cedents.csv"
    if not path.exists() or "cedent_name" not in pd.read_csv(path, nrows=0).columns:
        from src.data import make_data          # file missing or old format: rebuild
        path.parent.mkdir(exist_ok=True)
        make_data().to_csv(path, index=False)
    return pd.read_csv(path)


def train(history):
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
    return model.fit(history[FEATURES], history["churn"])


def contributions(model, df):
    """How much each factor pushes a cedent towards leaving (+) or staying (-)."""
    pre = model.named_steps["pre"]
    Xt = pre.transform(df[FEATURES])
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    names = [n.split("__")[1] for n in pre.get_feature_names_out()]
    c = pd.DataFrame(Xt * model.named_steps["clf"].coef_[0], columns=names)
    size_cols = [n for n in c.columns if n.startswith("size_")]
    c["size"] = c[size_cols].sum(axis=1)
    return c.drop(columns=size_cols)


def _top_reasons(row):
    c = row[list(REASONS)].sort_values(ascending=False)
    return list(c[c > 0].index[:2])


def score(model, df, margin, cost, success):
    df = df.reset_index(drop=True)
    p = model.predict_proba(df[FEATURES])[:, 1]
    reasons = contributions(model, df).apply(_top_reasons, axis=1)

    out = df[["cedent_id", "size", "premium_m"]].copy()
    out["cedent_name"] = df["cedent_name"] if "cedent_name" in df.columns else df["cedent_id"]
    for col, default in OPTIONAL_DEFAULTS.items():
        out[col] = df[col] if col in df.columns else default
    out["churn_prob"] = p
    out["risk"] = pd.cut(p, [0, 0.25, 0.5, 1.0], labels=["Low", "Medium", "High"],
                         include_lowest=True).astype(str)
    out["premium_at_risk"] = p * df["premium_m"]
    out["exp_loss"] = p * margin * df["premium_m"]
    out["exp_saving"] = success * out["exp_loss"] - cost
    out["reasons"] = reasons.apply(lambda r: " + ".join(REASONS[k][0] for k in r) or "-")
    out["action"] = reasons.apply(lambda r: REASONS[r[0]][1] if r else "Regular follow-up")
    return out