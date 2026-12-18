# CedentIQ dashboard. Run from the project root: streamlit run app/app.py
import html as htmllib
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core import FEATURES, LABELS, contributions, load_history, score, train  # noqa: E402

st.set_page_config(page_title="CedentIQ | Renewal Retention", page_icon="◆", layout="wide")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');
@property --p {syntax:'<number>'; inherits:false; initial-value:0;}
:root{--glass:rgba(255,255,255,.05);--line:rgba(255,255,255,.1);--mut:#8f9bc4;--v:#8b7cff;--c:#38e1ff;--ok:#2ee6a6;--warn:#ffc857;--bad:#ff5d73}
html,body,.stApp{font-family:'Inter',sans-serif}
.stApp{background:radial-gradient(900px 500px at 8% -8%,rgba(139,124,255,.30),transparent 60%),radial-gradient(800px 520px at 100% 0%,rgba(56,225,255,.18),transparent 55%),radial-gradient(700px 600px at 50% 120%,rgba(255,93,115,.13),transparent 60%),#0b1020;background-attachment:fixed}
[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}
.block-container{max-width:1280px;padding-top:1.6rem}
h1,h2,h3,.sf{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.02em}
::-webkit-scrollbar{width:8px;height:8px}::-webkit-scrollbar-thumb{background:rgba(139,124,255,.35);border-radius:8px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(22,29,58,.94),rgba(11,16,32,.97));border-right:1px solid var(--line)}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{font-size:.78rem!important;text-transform:uppercase;letter-spacing:.14em;color:var(--mut)}
.brand{display:flex;gap:12px;align-items:center;margin:4px 0 18px}
.brand .logo{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-size:1.3rem;color:#0b1020;background:linear-gradient(135deg,var(--v),var(--c));box-shadow:0 8px 24px rgba(139,124,255,.45);animation:pulse 3s ease-in-out infinite}
.brand b{font:700 1.15rem 'Space Grotesk';display:block}.brand small{color:var(--mut)}
.hero{position:relative;overflow:hidden;border-radius:26px;padding:42px 44px;margin-bottom:18px;border:1px solid var(--line);background:linear-gradient(135deg,rgba(139,124,255,.16),rgba(56,225,255,.07) 55%,rgba(255,255,255,.03));box-shadow:0 30px 80px rgba(0,0,0,.45);animation:up .7s both}
.orb{position:absolute;border-radius:50%;filter:blur(46px);opacity:.55;animation:float 9s ease-in-out infinite}
.o1{width:260px;height:260px;right:-60px;top:-80px;background:var(--v)}
.o2{width:200px;height:200px;right:200px;bottom:-110px;background:var(--c);animation-delay:-4s}
.pill{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:99px;font-size:.78rem;color:#cfd7ff;background:rgba(255,255,255,.07);border:1px solid var(--line);backdrop-filter:blur(10px)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 0 rgba(46,230,166,.7);animation:ping 2s infinite}
.ht{position:relative;font:700 clamp(2rem,4.2vw,3.3rem)/1.08 'Space Grotesk';letter-spacing:-.03em;margin:18px 0 12px}
.grad{background:linear-gradient(90deg,var(--v),var(--c),var(--v));background-size:200% auto;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 6s linear infinite}
.hs{position:relative;max-width:620px;color:#b4bfe6;font-size:1.02rem;line-height:1.6;margin:0}
.note{font-size:.82rem;color:var(--mut);margin:0 0 18px 4px}
.card{border-radius:20px;border:1px solid var(--line);background:linear-gradient(160deg,rgba(255,255,255,.075),rgba(255,255,255,.025));backdrop-filter:blur(16px);box-shadow:0 14px 40px rgba(0,0,0,.35),inset 0 1px 0 rgba(255,255,255,.07);transition:transform .35s cubic-bezier(.2,.8,.2,1),box-shadow .35s,border-color .35s;animation:up .6s both}
.card:hover{transform:perspective(900px) rotateX(2.5deg) rotateY(-2.5deg) translateY(-5px);border-color:rgba(139,124,255,.55);box-shadow:0 26px 60px rgba(0,0,0,.5),0 0 40px rgba(139,124,255,.18)}
.grid{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));margin-bottom:22px}
.kpi{position:relative;padding:20px 22px;overflow:hidden}
.kpi:before{content:"";position:absolute;left:0;top:0;height:3px;width:100%;background:linear-gradient(90deg,var(--v),var(--c))}
.kpi .ic{position:absolute;right:16px;top:14px;font-size:1.5rem;opacity:.9}
.kl{font-size:.78rem;text-transform:uppercase;letter-spacing:.12em;color:var(--mut)}
.kv{font:700 2rem 'Space Grotesk';margin:8px 0 2px}.ks{font-size:.8rem;color:var(--mut)}
.sec{margin:6px 0 14px}.sec h3{margin:0;font-size:1.3rem}.sec p{margin:2px 0 0;color:var(--mut);font-size:.88rem}
.spots{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));margin-bottom:22px}
.spot{display:flex;gap:18px;align-items:center;padding:20px}
.ring{--p:0;flex:none;position:relative;width:88px;height:88px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(var(--col) calc(var(--p)*1%),rgba(255,255,255,.09) 0);animation:ringin 1.4s cubic-bezier(.2,.8,.2,1);box-shadow:0 0 28px color-mix(in srgb,var(--col) 35%,transparent)}
.ring:before{content:"";position:absolute;inset:8px;border-radius:50%;background:#0f1630}
.ring span{position:relative;font:700 1.25rem 'Space Grotesk'}
.sb{flex:1;min-width:0}.rank{font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;color:var(--col);font-weight:600}
.sn{font:700 1.1rem 'Space Grotesk';margin:2px 0}.sm{font-size:.8rem;color:var(--mut)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 8px}
.chip{font-size:.72rem;padding:4px 10px;border-radius:99px;background:rgba(139,124,255,.16);border:1px solid rgba(139,124,255,.35);color:#d8d3ff}
.act{font-size:.82rem;color:#cfd7ff}
.sv{text-align:right;flex:none}.sv small{display:block;color:var(--mut);font-size:.7rem}.sv b{font:700 1.25rem 'Space Grotesk';color:var(--ok)}
.stats{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));margin-top:18px}
.stat{padding:12px 14px;border-radius:14px;background:rgba(255,255,255,.04);border:1px solid var(--line)}
.stat small{color:var(--mut);font-size:.72rem;text-transform:uppercase;letter-spacing:.1em}.stat b{display:block;font:700 1.25rem 'Space Grotesk';margin-top:2px}
.big{padding:26px;margin-bottom:16px}.bigtop{display:flex;gap:24px;align-items:center;flex-wrap:wrap}
.stTabs [data-baseweb="tab-list"]{gap:6px;background:var(--glass);padding:6px;border-radius:16px;border:1px solid var(--line);width:fit-content;margin-bottom:10px}
.stTabs [data-baseweb="tab"]{border-radius:11px;padding:8px 20px;color:var(--mut);transition:all .25s}
.stTabs [data-baseweb="tab"]:hover{color:#fff;background:rgba(255,255,255,.07)}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,rgba(139,124,255,.95),rgba(56,225,255,.8));color:#fff!important;box-shadow:0 8px 22px rgba(139,124,255,.4)}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.stDownloadButton button{border-radius:12px;border:0;background:linear-gradient(135deg,var(--v),var(--c));color:#0b1020;font-weight:600;padding:.55rem 1.2rem;transition:all .25s}
.stDownloadButton button:hover{transform:translateY(-2px) scale(1.02);box-shadow:0 12px 28px rgba(139,124,255,.45);color:#0b1020}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:16px;overflow:hidden;box-shadow:0 14px 40px rgba(0,0,0,.35)}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:20px!important;border:1px solid var(--line)!important;background:var(--glass);backdrop-filter:blur(14px);transition:border-color .3s,box-shadow .3s}
[data-testid="stVerticalBlockBorderWrapper"]:hover{border-color:rgba(139,124,255,.4)!important;box-shadow:0 18px 44px rgba(0,0,0,.35)}
[data-testid="stAlert"]{border-radius:14px;backdrop-filter:blur(10px)}
[data-testid="stSelectbox"] div[data-baseweb="select"]>div,[data-testid="stMultiSelect"] div[data-baseweb="select"]>div{border-radius:12px;background:rgba(255,255,255,.05);border-color:var(--line)}
[data-testid="stFileUploaderDropzone"]{border-radius:14px;border:1px dashed rgba(139,124,255,.5);background:rgba(139,124,255,.06)}
.foot{text-align:center;color:var(--mut);font-size:.78rem;margin:34px 0 8px}
@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(22px)}}
@keyframes shine{to{background-position:200% center}}
@keyframes pulse{0%,100%{box-shadow:0 8px 24px rgba(139,124,255,.45)}50%{box-shadow:0 8px 38px rgba(56,225,255,.6)}}
@keyframes ping{70%{box-shadow:0 0 0 9px rgba(46,230,166,0)}100%{box-shadow:0 0 0 0 rgba(46,230,166,0)}}
@keyframes ringin{from{--p:0}}

.card{position:relative;overflow:hidden}
.card:after{content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(115deg,transparent 35%,rgba(255,255,255,.1) 50%,transparent 65%);transform:translateX(-120%);transition:transform .9s}
.card:hover:after{transform:translateX(120%)}
.hero:before{content:"";position:absolute;inset:0;pointer-events:none;background-image:radial-gradient(rgba(255,255,255,.08) 1px,transparent 1px);background-size:22px 22px;-webkit-mask-image:linear-gradient(90deg,transparent,#000 70%);mask-image:linear-gradient(90deg,transparent,#000 70%);animation:drift 24s linear infinite}
.o3{width:150px;height:150px;left:45%;top:-70px;background:var(--ok);opacity:.3;animation-delay:-2s}
.ring{animation:ringin 1.4s cubic-bezier(.2,.8,.2,1),glow 2.8s ease-in-out 1.4s infinite}
.sec h3{display:inline-block}
.sec h3:after{content:"";display:block;height:3px;border-radius:3px;margin-top:6px;background:linear-gradient(90deg,var(--v),var(--c));animation:grow .9s .2s both}
.stTabs [data-baseweb="tab-panel"]{animation:up .5s both}
[data-testid="stVerticalBlockBorderWrapper"]{animation:up .6s both}
@property --a{syntax:'<integer>';inherits:false;initial-value:0}
@property --b{syntax:'<integer>';inherits:false;initial-value:0}
.cnt{counter-reset:a var(--a) b var(--b);animation:count 1.7s cubic-bezier(.2,.8,.2,1) both}
.cnt:after{content:attr(data-p) counter(a) attr(data-s)}
.cnt.d:after{content:attr(data-p) counter(a) "." counter(b) attr(data-s)}
.brand b{background:linear-gradient(90deg,#fff,var(--c),#fff);background-size:200% auto;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 5s linear infinite}
[data-testid="stSidebar"]{border-right:1px solid transparent;border-image:linear-gradient(180deg,var(--v),rgba(255,255,255,.05) 40%,var(--c)) 1}
[data-testid="stSidebar"]>div:first-child{background:radial-gradient(320px 280px at 0% 0%,rgba(139,124,255,.25),transparent 70%),radial-gradient(280px 320px at 100% 100%,rgba(56,225,255,.16),transparent 70%)}
[data-testid="stSidebar"] h2{display:flex;align-items:center;gap:8px;margin-top:14px!important}
[data-testid="stSidebar"] h2:after{content:"";flex:1;height:1px;background:linear-gradient(90deg,var(--line),transparent)}
[data-testid="stSidebar"] [data-testid="stSlider"]{padding:12px 14px 6px;border-radius:14px;background:rgba(255,255,255,.04);border:1px solid var(--line);transition:all .3s}
[data-testid="stSidebar"] [data-testid="stSlider"]:hover{border-color:rgba(139,124,255,.55);box-shadow:0 0 24px rgba(139,124,255,.18);transform:translateX(3px)}
[data-testid="stSidebar"] [data-testid="stElementContainer"]{animation:slide .55s both}
[data-testid="stSidebar"] .stButton button{width:100%;border-radius:12px;background:rgba(255,255,255,.06);border:1px solid var(--line);color:#cfd7ff;transition:all .25s}
[data-testid="stSidebar"] .stButton button:hover{border-color:var(--v);color:#fff;transform:translateY(-1px);box-shadow:0 8px 22px rgba(139,124,255,.3)}
[data-testid="stSidebar"] [data-testid="stExpander"]{border-radius:14px;border:1px solid var(--line);background:rgba(255,255,255,.03)}
.mcard{padding:14px 16px;border-radius:16px;background:linear-gradient(160deg,rgba(255,255,255,.08),rgba(255,255,255,.03));border:1px solid var(--line);margin-bottom:10px}
.mcard small{color:var(--mut);text-transform:uppercase;letter-spacing:.12em;font-size:.68rem}
.mrow{display:flex;align-items:center;gap:8px}.msub{color:var(--mut);font-size:.78rem;margin-top:4px}
.formula{font:500 .92rem 'Space Grotesk';margin-top:6px;line-height:1.6;color:#cfd7ff}.formula b{color:var(--c)}
@keyframes count{from{--a:0;--b:0}}
@keyframes grow{from{width:0}to{width:100%}}
@keyframes drift{to{background-position:220px 220px}}
@keyframes glow{0%,100%{filter:brightness(1)}50%{filter:brightness(1.3)}}
@keyframes slide{from{opacity:0;transform:translateX(-18px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""

CSS += "".join(f'[data-testid="stSidebar"] [data-testid="stElementContainer"]:nth-child({i}){{animation-delay:{i * 60}ms}}' for i in range(1, 14))

COL = {"High": "#ff5d73", "Medium": "#ffc857", "Low": "#2ee6a6"}
GRAD = alt.Gradient(gradient="linear", x1=0, x2=0, y1=1, y2=0,
                    stops=[alt.GradientStop(color="#8b7cff", offset=0), alt.GradientStop(color="#38e1ff", offset=1)])
esc = htmllib.escape


def render(markup):
    st.markdown(" ".join(markup.split()), unsafe_allow_html=True)   # one line: no markdown code-block surprises


def style(chart, h=280):
    return (chart.properties(height=h).configure(background="transparent").configure_view(strokeWidth=0)
            .configure_axis(labelColor="#8f9bc4", titleColor="#8f9bc4", gridColor="rgba(255,255,255,0.07)",
                            domainColor="rgba(255,255,255,0.12)", tickColor="rgba(255,255,255,0.12)"))


def section(title, sub=""):
    render(f'<div class="sec"><h3>{title}</h3><p>{sub}</p></div>')


def chips(reasons):
    return "".join(f'<span class="chip">{esc(x)}</span>' for x in reasons.split(" + ") if x != "-")


def cnt(prefix, value, suffix="", decimals=False):
    """Number that counts up from 0 (pure CSS). Shows no thousands separator."""
    a, b = divmod(int(round(value * 10)), 10) if decimals else (int(round(value)), 0)
    return (f'<span class="cnt{" d" if decimals else ""}" data-p="{prefix}" data-s="{suffix}" '
            f'style="--a:{a};--b:{b}"></span>')


def ring(prob, color):
    return f'<div class="ring" style="--p:{prob * 100:.0f};--col:{color}"><span>{prob:.0%}</span></div>'


render(f"<style>{CSS}</style>")


@st.cache_resource
def get_model():
    return train(load_history())


model = get_model()


@st.cache_data
def history_size():
    return len(load_history())


# ---------------- Sidebar ----------------
DEFAULTS = {"margin": 0.10, "cost": 0.20, "success": 0.70, "capacity": 30}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_assumptions():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


render('<div class="brand"><div class="logo">◆</div><div><b>CedentIQ</b><small>Retention intelligence</small></div></div>')
render(f'<div class="mcard"><div class="mrow"><i class="dot"></i><b>Model ready</b></div>'
       f'<div class="msub">Logistic regression · trained on {history_size():,} renewals · {len(FEATURES)} factors</div></div>')

st.sidebar.header("⚙️ Assumptions")
margin = st.sidebar.slider("Margin lost if a cedent leaves", 0.05, 0.30, step=0.01, key="margin", format="%.2f",
                           help="Share of premium that is lost as margin.")
cost = st.sidebar.slider("Cost of acting per cedent (USD m)", 0.05, 1.00, step=0.05, key="cost")
success = st.sidebar.slider("Chance the action works", 0.10, 1.00, step=0.05, key="success",
                            help="Unknown in practice. Only a pilot can measure it.")
capacity = st.sidebar.slider("Cedents the team can handle", 5, 200, step=5, key="capacity")
render(f'<div class="mcard"><small>Live decision rule</small><div class="formula">Act when <b>p</b> × <b>{margin:.0%}</b> '
       f'× premium × <b>{success:.0%}</b> &gt; <b>${cost:.2f}m</b></div></div>')
st.sidebar.button("↺ Reset assumptions", on_click=reset_assumptions)

st.sidebar.header("📂 Data")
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
st.sidebar.header("🔎 Filters")
chosen = st.sidebar.multiselect("Region", regions, default=regions)
with st.sidebar.expander("How it works"):
    st.markdown("1. **Score** each cedent's chance of leaving.\n2. **Price it**: probability × margin × premium.\n3. **Act** only when the saving beats the cost.")
scored = scored[scored["region"].isin(chosen)]
worth = scored[scored["exp_saving"] > 0].sort_values("exp_saving", ascending=False)
picked = worth.head(capacity)

# ---------------- Hero + KPIs ----------------
render("""<div class="hero"><div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div>
<span class="pill"><i class="dot"></i> Live demo · synthetic data</span>
<div class="ht">Know who will leave,<br><span class="grad">before renewal does.</span></div>
<p class="hs">Model-driven retention intelligence for reinsurers. Spot at-risk treaties, understand why,
and spend your team's time only where it pays.</p></div>
<p class="note">Fictional cedent names and synthetic data. Savings depend on the assumptions in the sidebar.</p>""")

kpis = [("🏢", "Cedents in view", cnt("", len(scored)), "renewals analysed"),
        ("⚠️", "Premium at risk", cnt("$", scored['premium_at_risk'].sum(), "m"), "probability × premium"),
        ("🎯", "Priority cedents", cnt("", len(picked)), f"of {len(worth)} worth acting on"),
        ("💎", "Expected net saving", cnt("$", picked['exp_saving'].sum(), "m", True), f"at {success:.0%} success rate")]
render('<div class="grid">' + "".join(
    f'<div class="card kpi" style="animation-delay:{i * 80}ms"><div class="ic">{ic}</div><div class="kl">{l}</div>'
    f'<div class="kv">{v}</div><div class="ks">{s}</div></div>' for i, (ic, l, v, s) in enumerate(kpis)) + "</div>")

tab1, tab2, tab3, tab4 = st.tabs(["Priority list", "Portfolio", "Cedent detail", "Scenarios"])

# ---------------- Tab 1 ----------------
with tab1:
    if picked.empty:
        st.warning("No cedent is worth acting on with these assumptions. Try a lower cost or a higher success chance.")
    else:
        section("Top priorities", "Highest expected net saving first")
        spots = ""
        for i, (_, r) in enumerate(picked.head(3).iterrows()):
            col = COL[r["risk"]]
            spots += (f'<div class="card spot" style="--col:{col};animation-delay:{i * 90}ms">{ring(r["churn_prob"], col)}'
                      f'<div class="sb"><div class="rank">#{i + 1} priority · {r["risk"]} risk</div>'
                      f'<div class="sn">{esc(str(r["cedent_name"]))}</div>'
                      f'<div class="sm">{esc(str(r["region"]))} · {esc(str(r["treaty_type"]))} · renews in {int(r["days_to_renewal"])}d · ${r["premium_m"]:.1f}m</div>'
                      f'<div class="chips">{chips(r["reasons"])}</div><div class="act">→ {esc(r["action"])}</div></div>'
                      f'<div class="sv"><small>Expected saving</small><b>${r["exp_saving"]:.2f}m</b></div></div>')
        render(f'<div class="spots">{spots}</div>')

        section("Full priority list", "Sorted by expected net saving")
        view = picked[["cedent_name", "cedent_id", "region", "treaty_type", "premium_m", "churn_prob", "risk",
                       "days_to_renewal", "exp_saving", "reasons", "action"]].copy()
        view["churn_prob"] *= 100
        view.columns = ["Cedent", "ID", "Region", "Treaty", "Premium", "Churn risk", "Risk",
                        "Renews in (days)", "Expected saving", "Main reasons", "Recommended action"]
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "Premium": st.column_config.NumberColumn(format="$%.1fm"),
            "Churn risk": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
            "Expected saving": st.column_config.NumberColumn(format="$%.2fm")})
        urgent = int((picked["days_to_renewal"] <= 90).sum())
        st.caption(f"{urgent} of these {len(picked)} cedents renew within 90 days.")
        st.download_button("⬇ Download list (CSV)", picked.to_csv(index=False), "priority_cedents.csv", "text/csv")

# ---------------- Tab 2 ----------------
with tab2:
    a, b = st.columns(2)
    with a, st.container(border=True):
        section("Churn probability", "How risk is spread across cedents")
        st.altair_chart(style(alt.Chart(scored).mark_bar(color=GRAD, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("churn_prob:Q", bin=alt.Bin(maxbins=20), title="Churn probability"),
            y=alt.Y("count()", title="Cedents"))), width="stretch", theme=None)
    with b, st.container(border=True):
        section("Premium at risk by level", "Low below 25%, Medium to 50%, High above")
        by_risk = scored.groupby("risk", as_index=False)["premium_at_risk"].sum()
        st.altair_chart(style(alt.Chart(by_risk).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X("risk:N", sort=["Low", "Medium", "High"], title=None),
            y=alt.Y("premium_at_risk:Q", title="USD m"),
            color=alt.Color("risk:N", scale=alt.Scale(domain=list(COL), range=list(COL.values())), legend=None))),
            width="stretch", theme=None)
    with st.container(border=True):
        section("Premium at risk by region", "Where the exposure sits")
        by_region = scored.groupby("region", as_index=False)["premium_at_risk"].sum()
        st.altair_chart(style(alt.Chart(by_region).mark_bar(color="#8b7cff", cornerRadiusTopRight=6, cornerRadiusBottomRight=6).encode(
            x=alt.X("premium_at_risk:Q", title="Expected premium at risk (USD m)"),
            y=alt.Y("region:N", sort="-x", title=None)), 240), width="stretch", theme=None)

# ---------------- Tab 3 ----------------
with tab3:
    pool = scored.sort_values("exp_saving", ascending=False).head(100)
    idx = st.selectbox("Choose a cedent (top 100 by expected saving)", pool.index,
                       format_func=lambda i: f"{scored.at[i, 'cedent_name']} ({scored.at[i, 'cedent_id']})")
    r = scored.loc[idx]
    col = COL[r["risk"]]
    stats = [("Risk level", r["risk"]), ("Premium", f"${r['premium_m']:.1f}m"),
             ("Renews in", f"{int(r['days_to_renewal'])} days"), ("Expected saving", f"${r['exp_saving']:.2f}m")]
    render(f'<div class="card big" style="--col:{col}"><div class="bigtop">{ring(r["churn_prob"], col)}'
           f'<div class="sb"><div class="rank">{esc(str(r["region"]))} · {esc(str(r["treaty_type"]))}</div>'
           f'<div class="sn" style="font-size:1.5rem">{esc(str(r["cedent_name"]))}</div>'
           f'<div class="chips">{chips(r["reasons"])}</div><div class="act">Recommended: {esc(r["action"])}</div></div></div>'
           f'<div class="stats">' + "".join(f'<div class="stat"><small>{k}</small><b>{v}</b></div>' for k, v in stats) + '</div></div>')
    with st.container(border=True):
        section("Why this cedent is flagged", "Red pushes towards leaving, green towards staying")
        cdf = pd.DataFrame({"factor": [LABELS[k] for k in contrib.columns], "effect": contrib.loc[idx].values})
        st.altair_chart(style(alt.Chart(cdf).mark_bar(cornerRadius=5).encode(
            x=alt.X("effect:Q", title="← stays   |   leaves →"),
            y=alt.Y("factor:N", sort="-x", title=None),
            color=alt.condition(alt.datum.effect > 0, alt.value("#ff5d73"), alt.value("#2ee6a6"))), 260),
            width="stretch", theme=None)
        st.caption("Based on model weights. It shows association, not proof that changing a factor will keep the cedent.")

# ---------------- Tab 4 ----------------
with tab4:
    with st.container(border=True):
        section("What if the action works only some of the time?", "Expected saving across success rates")
        rows = []
        for s in [0.3, 0.5, 0.7, 1.0]:
            sv = s * scored["exp_loss"] - cost
            rows.append({"success": f"{int(s * 100)}%", "saving": sv[sv > 0].sum()})
        st.altair_chart(style(alt.Chart(pd.DataFrame(rows)).mark_bar(color=GRAD, cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
            x=alt.X("success:N", sort=None, title="Chance the action works"),
            y=alt.Y("saving:Q", scale=alt.Scale(domainMin=0), title="Expected saving (USD m)")), 320),
            width="stretch", theme=None)
        st.caption("Assumes the model probabilities are right. A pilot (act on some cedents, not on others) is needed to measure the real success rate.")

render('<div class="foot">CedentIQ · demo built on synthetic data · decisions use probability × margin × premium × success rate</div>')