# Cedent Retention Dashboard

A tool that helps a reinsurer decide, **before renewal**, which cedents (the insurers that buy reinsurance) are likely to leave, why, and whether trying to keep them is worth the cost.

> **Important:** all data in this repo is **synthetic**. Results show how the method works. They are not findings about a real portfolio.

## The idea

A churn probability alone is not a decision. A 90% risk on a small cedent can be less important than a 40% risk on a very large one. So each cedent is scored by money:

```
flag if  probability x margin x premium x success_rate  >  cost of action
```

## What it does

1. Predicts each cedent's churn probability (logistic regression).
2. Estimates the expected loss and the expected saving from acting.
3. Explains the top reasons (price increase, slow claims, competitor offer, short relationship) and suggests an action.
4. Lets you change assumptions (margin, action cost, success rate, team capacity) and see the effect.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/data.py              # creates data/cedents.csv
streamlit run app/app.py
python -m pytest                # run tests
```

## Project layout

```
src/data.py      synthetic data generator
src/eda.py       charts of churn rate by feature
src/train.py     first model
src/validate.py  cross-validation, model comparison, calibration
src/decide.py    cost comparison of decision rules
src/core.py      reusable functions used by the dashboard
app/app.py       Streamlit dashboard
tests/           automated tests
```

## Results (synthetic data)

- Logistic regression: cross-validated AUC about 0.81. It beat XGBoost here (0.79), which is expected because the data was generated from a logistic formula. On real data, compare both again.
- Cost comparison (2000 cedents, margin 10%, action cost 0.2 million): doing nothing costs 530 million. The money-based rule costs 207 million if every action works, 337 million at 70% success and 486 million at 30% success.

## Limitations

- Data is synthetic, so the true relationships are known by construction.
- Savings assume actions succeed with the chosen probability. Only a pilot (act on some cedents, not on others, compare) can show whether an action really keeps a cedent.
- Reasons come from model weights. They show association, not cause.
- A real version should split by time (train on earlier renewal years, test on later ones) and check that every feature is known before renewal.

## Screenshot

![Dashboard](reports/dashboard.png)