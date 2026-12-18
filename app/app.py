# Step 7: Streamlit dashboard. Chalane ke liye: streamlit run app/app.py
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # taaki "from src.core import ..." chale

from src.core import FEATURES, load_history, score, train  # noqa: E402

st.set_page_config(page_title="Cedent Retention", layout="wide")
st.title("Cedent Retention Dashboard")
st.warning("Demo synthetic data par hai. Bachat ke numbers assumptions par tike hain, asli portfolio ke nahi.")


@st.cache_resource
def get_model():
    return train(load_history())


model = get_model()

# ---- Sidebar: assumptions aur data ----
st.sidebar.header("Assumptions")
margin = st.sidebar.slider("Margin (churn par premium ka hissa)", 0.05, 0.30, 0.10, 0.01)
cost = st.sidebar.slider("Action ka kharch per cedent (million)", 0.05, 1.00, 0.20, 0.05)
success = st.sidebar.slider("Action kaam karne ki probability", 0.10, 1.00, 0.70, 0.05)
capacity = st.sidebar.slider("Team kitne cedents sambhal sakti hai", 5, 200, 30, 5)

st.sidebar.header("Data")
upload = st.sidebar.file_uploader("Naye cedents ki CSV (optional)", type="csv")
st.sidebar.caption("Columns chahiye: cedent_id, " + ", ".join(FEATURES))

if upload is not None:
    data = pd.read_csv(upload)
    missing = [c for c in ["cedent_id"] + FEATURES if c not in data.columns]
    if missing:
        st.error(f"CSV me ye columns nahi hain: {missing}")
        st.stop()
else:
    data = load_history()

scored = score(model, data, margin, cost, success)
worth = scored[scored["exp_saving"] > 0].sort_values("exp_saving", ascending=False)
picked = worth.head(capacity)

# ---- Numbers ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cedents", len(scored))
c2.metric("Action layak (faayda > kharch)", len(worth))
c3.metric("Team ke liye chune gaye", len(picked))
c4.metric("Expected net saving (million)", f"{picked['exp_saving'].sum():.1f}")

# ---- Top list ----
st.subheader("Kise pehle sambhalein")
show = picked.rename(columns={
    "churn_prob": "churn prob", "exp_loss": "expected loss (m)",
    "exp_saving": "expected saving (m)", "premium_m": "premium (m)"})
st.dataframe(show.round(2), width="stretch", hide_index=True)
st.download_button("List CSV me download karo", picked.to_csv(index=False), "top_cedents.csv", "text/csv")

# ---- Success rate sensitivity ----
st.subheader("Success rate badalne par expected saving")
rows = []
for s in [0.3, 0.5, 0.7, 1.0]:
    sv = s * scored["exp_loss"] - cost
    rows.append({"success rate": f"{int(s * 100)}%", "expected saving (m)": sv[sv > 0].sum()})
chart = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
    x=alt.X("success rate:N", sort=None, title="Action kaam karne ki probability"),
    y=alt.Y("expected saving (m):Q", scale=alt.Scale(domainMin=0), title="Expected saving (million)"),
)
st.altair_chart(chart, width="stretch")
st.caption("Ye model ki probabilities sahi maan kar nikala gaya andaaza hai. Pilot se hi pata chalega ki action sach me kaam karta hai.")