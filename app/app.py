# Streamlit dashboard. Run from the project root: streamlit run app/app.py
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core import FEATURES, LABELS, contributions, load_history, score, train  # noqa: E402

RISK_COLORS = alt.Scale(domain=["Low", "Medium", "High"], range=["#2e9e6b", "#f0a202", "#d64550"])

st.set_page_config(page_title="Renewal Retention Monitor", page_icon="📉", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
h1 {font-weight: 700; letter-spacing: -0.5px;}
[data-testid="stMetricValue"] {font-size: 1.7rem;}
</style>""", unsafe_allow_html=True)

st.title("Renewal Retention Monitor")
st.caption("Which cedents may leave at renewal, why, and whether acting is worth the cost.")
st.info("Demo on **synthetic data** with fictional cedent names. Savings depend on the assumptions in the sidebar.", icon="ℹ️")


@st.cache_resource
def get_model():
    return train(load_history())


model = get_model()

# ---------------- Sidebar ----------------
st.sidebar.header("Assumptions")
margin = st.sidebar.slider("Margin lost if a cedent leaves", 0.05, 0.30, 0.10, 0.01, format="%.2f",
                           help="Share of premium that is lost as margin.")
cost = st.sidebar.slider("Cost of acting per cedent (USD m)", 0.05, 1.00, 0.20, 0.05)
success = st.sidebar.slider("Chance the action works", 0.10, 1.00, 0.70, 0.05,
                            help="Unknown in practice. Only a pilot can measure it.")
capacity = st.sidebar.slider("Cedents the team can handle", 5, 200, 30, 5)

st.sidebar.header("Data")
upload = st.sidebar.file_uploader("Upload upcoming renewals (CSV)", type="csv")
st.sidebar.caption("Required columns: cedent_id, " + ", ".join(FEATURES))

if upload is not None:
    data = pd.read_csv(upload)
    missing = [c for c in ["cedent_id"] + FEATURES if c not in data.columns]
    if missing:
        st.error(f"Missing columns in the CSV: {missing}")
        st.stop()
else:
    data = load_history()
data = data.reset_index(drop=True)

scored = score(model, data, margin, cost, success)
contrib = contributions(model, data)

regions = sorted(scored["region"].unique())
chosen = st.sidebar.multiselect("Region", regions, default=regions)
scored = scored[scored["region"].isin(chosen)]

worth = scored[scored["exp_saving"] > 0].sort_values("exp_saving", ascending=False)
picked = worth.head(capacity)

# ---------------- KPI cards ----------------
kpis = [
    ("Cedents in view", f"{len(scored):,}"),
    ("Expected premium at risk", f"${scored['premium_at_risk'].sum():,.0f}m"),
    ("Priority cedents", f"{len(picked)} of {len(worth)} worthwhile"),
    ("Expected net saving", f"${picked['exp_saving'].sum():,.1f}m"),
]
for col, (label, value) in zip(st.columns(4), kpis):
    with col:
        with st.container(border=True):
            st.metric(label, value)

tab1, tab2, tab3, tab4 = st.tabs(["Priority list", "Portfolio", "Cedent detail", "Scenarios"])

# ---------------- Tab 1: priority list ----------------
with tab1:
    if picked.empty:
        st.warning("No cedent is worth acting on with these assumptions. Try a lower cost or a higher success chance.")
    else:
        view = picked[["cedent_name", "cedent_id", "region", "treaty_type", "premium_m", "churn_prob",
                       "risk", "days_to_renewal", "exp_saving", "reasons", "action"]].copy()
        view["churn_prob"] *= 100
        view.columns = ["Cedent", "ID", "Region", "Treaty", "Premium", "Churn risk", "Risk",
                        "Renews in (days)", "Expected saving", "Main reasons", "Recommended action"]
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "Premium": st.column_config.NumberColumn(format="$%.1fm"),
            "Churn risk": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
            "Expected saving": st.column_config.NumberColumn(format="$%.2fm"),
        })
        urgent = int((picked["days_to_renewal"] <= 90).sum())
        st.caption(f"{urgent} of these {len(picked)} cedents renew within 90 days. Ranked by expected net saving.")
        st.download_button("Download list (CSV)", picked.to_csv(index=False), "priority_cedents.csv", "text/csv")

# ---------------- Tab 2: portfolio ----------------
with tab2:
    a, b = st.columns(2)
    with a:
        st.subheader("Churn probability across cedents")
        st.altair_chart(alt.Chart(scored).mark_bar(color="#1f5fbf").encode(
            x=alt.X("churn_prob:Q", bin=alt.Bin(maxbins=20), title="Churn probability"),
            y=alt.Y("count()", title="Cedents")), width="stretch")
    with b:
        st.subheader("Premium at risk by risk level")
        by_risk = scored.groupby("risk", as_index=False)["premium_at_risk"].sum()
        st.altair_chart(alt.Chart(by_risk).mark_bar().encode(
            x=alt.X("risk:N", sort=["Low", "Medium", "High"], title="Risk level"),
            y=alt.Y("premium_at_risk:Q", title="Expected premium at risk (USD m)"),
            color=alt.Color("risk:N", scale=RISK_COLORS, legend=None)), width="stretch")
    st.subheader("Premium at risk by region")
    by_region = scored.groupby("region", as_index=False)["premium_at_risk"].sum()
    st.altair_chart(alt.Chart(by_region).mark_bar(color="#1f5fbf").encode(
        x=alt.X("premium_at_risk:Q", title="Expected premium at risk (USD m)"),
        y=alt.Y("region:N", sort="-x", title=None)), width="stretch")
    st.caption("Risk levels: Low below 25%, Medium 25% to 50%, High above 50% churn probability.")

# ---------------- Tab 3: cedent detail ----------------
with tab3:
    pool = scored.sort_values("exp_saving", ascending=False).head(100)
    idx = st.selectbox("Cedent (top 100 by expected saving)", pool.index,
                       format_func=lambda i: f"{scored.at[i, 'cedent_name']} ({scored.at[i, 'cedent_id']})")
    r = scored.loc[idx]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Churn risk", f"{r['churn_prob']:.0%}", r["risk"], delta_color="off")
    m2.metric("Premium", f"${r['premium_m']:.1f}m")
    m3.metric("Renews in", f"{int(r['days_to_renewal'])} days")
    m4.metric("Expected saving", f"${r['exp_saving']:.2f}m")
    st.markdown(f"**Main reasons:** {r['reasons']}")
    st.success(f"Recommended action: {r['action']}")

    cdf = pd.DataFrame({"factor": [LABELS[k] for k in contrib.columns], "effect": contrib.loc[idx].values})
    st.altair_chart(alt.Chart(cdf).mark_bar().encode(
        x=alt.X("effect:Q", title="Pushes towards staying  <  0  >  pushes towards leaving"),
        y=alt.Y("factor:N", sort="-x", title=None),
        color=alt.condition(alt.datum.effect > 0, alt.value("#d64550"), alt.value("#2e9e6b"))), width="stretch")
    st.caption("Based on model weights. It shows association, not proof that changing a factor will keep the cedent.")

# ---------------- Tab 4: scenarios ----------------
with tab4:
    st.subheader("Expected saving if the action works only some of the time")
    rows = []
    for s in [0.3, 0.5, 0.7, 1.0]:
        sv = s * scored["exp_loss"] - cost
        rows.append({"success": f"{int(s * 100)}%", "saving": sv[sv > 0].sum()})
    st.altair_chart(alt.Chart(pd.DataFrame(rows)).mark_bar(color="#1f5fbf").encode(
        x=alt.X("success:N", sort=None, title="Chance the action works"),
        y=alt.Y("saving:Q", scale=alt.Scale(domainMin=0), title="Expected saving (USD m)")), width="stretch")
    st.caption("Assumes the model probabilities are right. A pilot (act on some cedents, not on others) is needed to measure the real success rate.")