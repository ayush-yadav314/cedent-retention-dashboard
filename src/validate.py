# Step 4: cross-validation aur model comparison
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "cedents.csv")

num = ["years_rel", "premium_m", "price_chg", "claim_days", "comp_offer"]
cat = ["size"]
X, y = df[num + cat], df["churn"]

pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(), cat)])
models = {
    "LogReg": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))]),
    "XGBoost": Pipeline([("pre", pre), ("clf", XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, eval_metric="logloss"))]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, m in models.items():
    aucs = []
    for tr, te in cv.split(X, y):
        m.fit(X.iloc[tr], y.iloc[tr])
        aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
    proba = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
    print(f"{name:8s} AUC {np.mean(aucs):.3f} (+/- {np.std(aucs):.3f}) | "
          f"Brier {brier_score_loss(y, proba):.4f}")

    # Calibration: predicted probability vs asli churn rate (10 buckets)
    bucket = pd.qcut(proba, 10, duplicates="drop")
    table = pd.DataFrame({"predicted": proba, "actual": y}).groupby(bucket, observed=True).mean()
    print(table.round(3).to_string(index=False), "\n")