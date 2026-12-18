# Step 3: pehla model (Logistic Regression)
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "cedents.csv")

num = ["years_rel", "premium_m", "price_chg", "claim_days", "comp_offer"]
cat = ["size"]
X = df[num + cat]
y = df["churn"]

# 80% train, 20% test. stratify = dono me churn ka ratio same rahe
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Pipeline: scaling + encoding + model ek saath, taaki naye data par bhi chale
pre = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(), cat),
])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]   # churn ki probability
print("Test AUC:", round(roc_auc_score(y_test, proba), 3))
print("Accuracy (threshold 0.5):", round(accuracy_score(y_test, proba > 0.5), 3))
print("Baseline accuracy (sab ko 'ruki' bolo):", round(1 - y_test.mean(), 3))

# Model ne kis feature ko kitna weight diya
names = model.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names)
print("\nWeights (plus = jaane ka khatra badhta hai):")
print(coefs.sort_values(ascending=False).round(2))

joblib.dump(model, ROOT / "models" / "logreg.joblib")
print("\nSaved: models/logreg.joblib")