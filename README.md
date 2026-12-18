<div align="center">

# ◆ CedentIQ

### Know which cedents will leave, *before renewal does.*

Model-driven retention intelligence for reinsurers: spot at-risk treaties, understand **why**, and spend your team's time only where it **pays**.

[![Live Demo](https://img.shields.io/badge/▶_LIVE_DEMO-Open_the_dashboard-8b7cff?style=for-the-badge)](https://cedent-retention-dashboard.streamlit.app)

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-model-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-6_passing-2ea44f)
![Data](https://img.shields.io/badge/data-synthetic-ffc857)

<br>

<img src="reports/dashboard.png" alt="CedentIQ dashboard" width="92%">

<sub>All data is synthetic and cedent names are fictional.</sub>

**[The problem](#-the-problem) · [How it decides](#-how-it-decides) · [Results](#-results) · [Quick start](#-quick-start) · [Layout](#-project-layout) · [Limits](#-limitations) · [Roadmap](#-roadmap) · [FAQ](#-faq)**

</div>

---

## 🎯 The problem

A reinsurer sells protection to **cedents** (insurance companies). Every year each treaty comes up for renewal, and a large cedent that leaves takes its premium with it. The team cannot call everyone, so three questions matter **before** renewal:

1. Who is likely to leave?
2. Why?
3. Is it worth the effort to keep them?

> A 90% risk on a small cedent can matter less than a 40% risk on a huge one. A probability alone is not a decision.

## 🧠 How it decides

```mermaid
flowchart LR
    A[Cedent data] --> B[Logistic regression]
    B --> C[Churn probability p]
    C --> D{"p × margin × premium × success > cost ?"}
    D -- yes --> E[Priority list with reasons and action]
    D -- no --> F[Regular follow-up]
```

A cedent is flagged only when the **expected saving beats the cost of acting**:

```
flag  if   p  ×  margin  ×  premium  ×  success rate   >   cost of action
```

Every term is a slider in the dashboard, so you can see how the answer changes when the assumptions change.

## ✨ What you get

| Tab | What it shows |
|---|---|
| **Priority list** | Top 3 spotlight cards, then the full ranked table with churn risk, renewal urgency, reasons and recommended action. Download as CSV. |
| **Portfolio** | Churn probability spread, premium at risk by risk level and by region. |
| **Cedent detail** | One cedent in depth, with a chart of the factors pushing it towards leaving or staying. |
| **Scenarios** | Expected saving if the action works 30%, 50%, 70% or 100% of the time. |

The sidebar holds the assumptions (margin, cost, success rate, team capacity), a live view of the decision rule, a region filter and CSV upload for new renewals.

## 📊 Results

Numbers below are on **synthetic data**, with margin 10% and action cost 0.2m per cedent (2000 cedents, cost in USD m, lower is better).

| Action works... | Do nothing | Flag everyone | Threshold p > 0.3 | **Money-based rule** | Saving vs nothing |
|---|---|---|---|---|---|
| 100% of the time | 530 | 400 | 338 | **207** `████████░░░░░░░░░░░░` | 61% |
| 70% | 530 | 559 | 422 | **337** `█████████████░░░░░░░` | 36% |
| 50% | 530 | 665 | 478 | **418** `████████████████░░░░` | 21% |
| 30% | 530 | 771 | 534 | **486** `██████████████████░░` | 8% |

- The money-based rule beats every alternative at every success rate.
- The headline saving **depends heavily on how often the action works**, which nobody knows until a pilot is run.
- Model check (5-fold cross-validation): logistic regression **AUC 0.81** vs XGBoost **0.79**. Logistic regression won here, and its reasons are easy to explain. That is expected because the data was generated from a logistic formula, so real data must repeat this comparison.

<details>
<summary><b>Why not just look at accuracy?</b></summary>

About 80% of cedents stay, so a model that says "nobody will leave" is already 80.5% accurate and completely useless. The project judges the model with AUC, calibration, and the **money** the decisions save.
</details>

## 🚀 Quick start

```bash
git clone https://github.com/ayush-yadav314/cedent-retention-dashboard.git
cd cedent-retention-dashboard

python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app/app.py          # data is created automatically on first run
python -m pytest                  # 6 tests
```

<details>
<summary><b>Use your own renewals (CSV upload)</b></summary>

Upload a CSV in the sidebar with these columns: `cedent_id, years_rel, premium_m, price_chg, claim_days, comp_offer, size`.
Optional columns that improve the display: `cedent_name, region, treaty_type, days_to_renewal`. No `churn` column is needed, because the model is trained on the built-in history and scores your file.
</details>

## 🗂 Project layout

```mermaid
flowchart TB
    D["src/data.py<br/>synthetic data"] --> C["src/core.py<br/>train, explain, score"]
    C --> A["app/app.py<br/>Streamlit dashboard"]
    C --> T["tests/<br/>6 automated tests"]
```

<details>
<summary><b>Every file explained</b></summary>

| Path | Purpose |
|---|---|
| `src/data.py` | Generates the synthetic cedents and their churn |
| `src/eda.py` | Churn-rate charts by feature |
| `src/train.py` | First logistic regression model |
| `src/validate.py` | Cross-validation, model comparison, calibration check |
| `src/decide.py` | Cost comparison of decision rules |
| `src/explain.py` | Command-line version of reasons and actions |
| `src/core.py` | Reusable functions used by the dashboard |
| `app/app.py` | The dashboard |
| `tests/test_core.py` | Data, probability, formula and sanity tests |
| `.streamlit/config.toml` | Dark theme |
</details>

## ⚠️ Limitations

- **The data is synthetic.** The true relationships are known by construction, so this shows how the method works, not what a real portfolio looks like.
- **Savings assume the action works** with the chosen probability. Only a pilot (act on some cedents, not on others, compare) can measure it.
- **Reasons come from model weights.** They show association, not proof that changing a factor keeps the cedent.
- The dashboard trains and scores on the same history, so its numbers are not an accuracy claim. Accuracy is judged only through cross-validation.

## 🛣 Roadmap

- [x] Synthetic data, exploration, model, validation
- [x] Money-based decision rule with success-rate scenarios
- [x] Reasons and recommended actions per cedent
- [x] Interactive dashboard, tests, live deployment
- [ ] Time-based validation (train on earlier renewal years, test on later ones)
- [ ] Check every feature is known *before* renewal on real data
- [ ] Pilot design to measure the real success rate of retention actions
- [ ] AI-written call brief for the relationship manager

## ❓ FAQ

<details>
<summary><b>Is this real data?</b></summary>
No. It is synthetic, and every cedent name is fictional. Real cedent data is confidential.
</details>

<details>
<summary><b>How would it work on real data?</b></summary>
Train on earlier renewal years, test on the next year, compare logistic regression and XGBoost again, then run a small pilot to see whether the actions really retain cedents.
</details>

<details>
<summary><b>Will lowering the price keep a cedent?</b></summary>
Unknown. The model shows that cedents with bigger price increases leave more often. That is a correlation, not proof of cause.
</details>

<details>
<summary><b>Where do the 10% margin and 0.2m cost come from?</b></summary>
They are placeholders. A real business supplies them, which is why they are sliders.
</details>

---

<div align="center">

Built by [Ayush](https://github.com/ayush-yadav314) · Python, scikit-learn, Streamlit

</div>