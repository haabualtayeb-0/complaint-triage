import html
import textwrap
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

def _api_url() -> str:
    url = os.environ.get("API_URL")
    if not url:
        try:
            url = st.secrets.get("API_URL")
        except Exception:
            url = None
    return (url or "http://localhost:8000").rstrip("/")


API_URL = _api_url()
ASSETS = Path(__file__).parent / "assets"

ACCENT = "#6a4ce2"
ACCENT_DARK = "#3a2492"
ACCENT_TINT = "#efecfd"
ORANGE = "#f47230"
AQUA = "#00b894"
RAMPS = {
    "violet": ["#ece9fc", "#d2cbf8", "#b2a5f2", "#907deb", "#6a4ce2", "#5235c0", "#3a2492"],
    "orange": ["#fde8dc", "#fbc9ad", "#f8a57b", "#f47230", "#d45a1c", "#a84513", "#7a320e"],
    "aqua": ["#d9f6ee", "#a6ead9", "#66d8bd", "#00b894", "#009a7c", "#007a63", "#005a49"],
}
NEUTRAL = "#c9c6d6"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BORDER = "#e6e3f1"
FONT = "Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"
STATUS = {
    "good": ("#0aac23", "✓"),
    "warning": ("#fbb315", "!"),
    "serious": ("#f18a59", "!"),
    "critical": ("#dc3c3d", "✕"),
}
EMOTION_EMOJI = {"anger": "😠", "disgust": "🤢", "fear": "😨", "joy": "😊",
                 "neutral": "😐", "sadness": "😢", "surprise": "😮"}
PLOT_CONFIG = {"displayModeBar": False}

EXAMPLES = {
    "Credit report error": "Equifax has a collection account on my credit report for a medical bill that isn't mine. "
                           "I disputed it twice and they keep saying it's verified. I'm scared it will ruin my mortgage application.",
    "Student loan servicer": "MOHELA lost my payment records and now says I'm behind on my student loans. "
                             "I've called five times and nobody responds. I'm furious.",
    "Payment app scam": "I sent $500 through an app to pay for a puppy and it was a scam. The company refuses to refund me.",
    "Overdraft fees": "Chase charged me overdraft fees three times in one day even though my paycheck had already been deposited.",
    "Debt collector threats": "A debt collector calls me every day at work about a debt from 2009 and threatened to have me arrested.",
}

CSS = f"""
<style>
.block-container {{ padding-top: 5.4rem; padding-bottom: 3rem; max-width: 1360px; }}
[data-testid="stHeader"] {{ border-bottom: 1px solid {BORDER}; }}

/* page header: gradient hero */
.page-head {{ position: relative; overflow: hidden; margin: 0 0 1.4rem; padding: 30px 34px 30px;
  border-radius: 20px; color: #fff;
  background: radial-gradient(circle at 85% 20%, rgba(255,255,255,.16) 0, rgba(255,255,255,0) 32%),
              linear-gradient(120deg, #24145f 0%, #4b2fc9 42%, #7f56ef 72%, #c25fb3 100%);
  box-shadow: 0 14px 34px rgba(74, 48, 190, .22); }}
.page-head::after {{ content: ""; position: absolute; right: -70px; bottom: -120px; width: 320px; height: 320px;
  border-radius: 50%; border: 44px solid rgba(255,255,255,.07); }}
.page-head .eyebrow {{ font-size: .74rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase;
  color: rgba(255,255,255,.78); }}
.page-head h1 {{ font-size: 2rem; font-weight: 750; letter-spacing: -.02em; margin: .25rem 0 .45rem; padding: 0; color: #fff; }}
.page-head p {{ color: rgba(255,255,255,.86); margin: 0; max-width: 820px; font-size: .98rem; line-height: 1.55; }}
.page-head p b {{ color: #fff; font-weight: 650; }}

/* cards: containers keyed card_* */
div[class*="st-key-card_"] {{
  background: #fff; border: 1px solid {BORDER}; border-radius: 14px;
  padding: 20px 22px 22px; box-shadow: 0 1px 3px rgba(40,26,102,.06); margin-bottom: 14px;
}}
div[class*="st-key-card_"] [data-testid="stElementContainer"] {{ margin-bottom: 4px; }}
.card-title {{ font-weight: 650; font-size: 1.02rem; color: {TEXT}; line-height: 1.3; }}
.card-sub {{ color: {TEXT_2}; font-size: .84rem; margin-top: 2px; line-height: 1.4; }}
div[class*="st-key-card_feedback"] .card-sub {{ padding-bottom: 16px; }}
/* feedback thumbs: right-aligned, green up / red down, filled when chosen */
div[class*="st-key-card_feedback"] [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] {{ align-items: flex-end; }}
div[class*="st-key-card_feedback"] [role="radiogroup"] {{ gap: 10px; }}
div[class*="st-key-card_feedback"] [data-testid="stFeedbackButton"] {{ border-radius: 10px; padding: 8px 10px; transition: all .15s; }}
div[class*="st-key-card_feedback"] [aria-label="Thumbs up"] {{ color: {STATUS["good"][0]}; background: rgba(10,172,35,.10); }}
div[class*="st-key-card_feedback"] [aria-label="Thumbs down"] {{ color: {STATUS["critical"][0]}; background: rgba(220,60,61,.10); }}
div[class*="st-key-card_feedback"] [aria-label="Thumbs up"]:hover {{ background: rgba(10,172,35,.20); }}
div[class*="st-key-card_feedback"] [aria-label="Thumbs down"]:hover {{ background: rgba(220,60,61,.20); }}
div[class*="st-key-card_feedback"] [aria-label="Thumbs up"][aria-checked="true"] {{ color: #fff; background: {STATUS["good"][0]}; }}
div[class*="st-key-card_feedback"] [aria-label="Thumbs down"][aria-checked="true"] {{ color: #fff; background: {STATUS["critical"][0]}; }}
div[class*="st-key-card_"] [data-testid="stExpander"] details {{ border: none; border-top: 1px solid {GRID}; border-radius: 0; }}
div[class*="st-key-card_"] [data-testid="stExpander"] summary {{ padding: .45rem 0; font-size: .84rem; color: {TEXT_2}; }}
div[class*="st-key-card_"] [data-testid="stExpander"] summary:hover {{ color: {ACCENT}; }}

/* KPI tiles */
.kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin: 4px 0 24px; }}
.kpi {{ background: #fff; border: 1px solid {BORDER}; border-radius: 16px; padding: 16px 18px 12px;
       box-shadow: 0 1px 3px rgba(40,26,102,.06); }}
.kpi-top {{ display: flex; align-items: center; gap: 10px; }}
.kpi-icon {{ width: 32px; height: 32px; border-radius: 10px; display: inline-flex; align-items: center;
            justify-content: center; font-size: 1rem; }}
.kpi .label {{ font-size: .82rem; color: {TEXT_2}; font-weight: 550; }}
.kpi .value {{ font-size: 1.85rem; font-weight: 750; letter-spacing: -.02em; color: {TEXT}; margin-top: 10px;
              font-variant-numeric: tabular-nums; }}
.kpi .sub {{ font-size: .78rem; color: {TEXT_2}; margin-top: 2px; }}
.kpi svg {{ display: block; width: 100%; height: 38px; margin-top: 8px; }}

/* triage result tiles */
.verdict {{ display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }}
.verdict .to {{ font-size: .8rem; color: {TEXT_2}; font-weight: 500; text-transform: uppercase; letter-spacing: .06em; }}
.verdict .company {{ font-size: 1.45rem; font-weight: 700; letter-spacing: -.01em; }}
.crumbs {{ color: {TEXT_2}; font-size: .9rem; margin-top: 6px; line-height: 1.5; }}
.crumbs b {{ color: {TEXT}; font-weight: 600; }}
.crumbs .sep {{ color: {AXIS}; margin: 0 6px; }}
.tiles {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 16px 0 6px; }}
.tile {{ background: #fff; border: 1px solid {BORDER}; border-radius: 14px; padding: 14px 16px;
        display: flex; flex-direction: column; gap: 8px; }}
.tile .label {{ font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {TEXT_2}; }}
.tile .value {{ font-size: 1.02rem; font-weight: 650; color: {TEXT}; line-height: 1.3; min-height: 2.6em;
               display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }}
.tile .sub {{ font-size: .8rem; color: {TEXT_2}; line-height: 1.35; }}
.tile .extra {{ font-size: .78rem; color: {TEXT_2}; line-height: 1.35; padding-top: 8px; border-top: 1px solid {GRID}; }}
.tile .note {{ font-size: .76rem; color: #6b4e00; background: #fff6dd; border-radius: 8px; padding: 6px 8px; line-height: 1.35; }}
.meter {{ height: 6px; background: #eeecf6; border-radius: 4px; overflow: hidden; }}
.meter span {{ display: block; height: 100%; background: {ACCENT}; border-radius: 4px; }}

/* probability bars + risk table (Why the Agent Thinks So) */
.sec {{ font-weight: 650; font-size: .9rem; color: {TEXT}; margin: 14px 0 10px; }}
.sec span {{ font-weight: 400; color: {TEXT_2}; }}
.bars {{ display: flex; flex-direction: column; gap: 10px; margin-bottom: 22px; }}
.bar-row {{ display: grid; grid-template-columns: 300px minmax(0, 1fr) 48px; gap: 14px; align-items: center; font-size: .86rem; }}
.bars.narrow .bar-row {{ grid-template-columns: 112px minmax(0, 1fr) 44px; }}
.bar-label {{ color: {TEXT}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.bar-track {{ height: 10px; background: #eeecf6; border-radius: 4px; overflow: hidden; }}
.bar-track span {{ display: block; height: 100%; background: {ACCENT}; border-radius: 4px; }}
.bar-value {{ text-align: right; color: {TEXT}; font-variant-numeric: tabular-nums; }}
.two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 36px; }}
[data-testid="stMarkdownContainer"] table.risk {{ width: 100%; border-collapse: collapse; border: none !important;
  font-size: .86rem; margin-top: 10px; table-layout: fixed; }}
[data-testid="stMarkdownContainer"] table.risk th,
[data-testid="stMarkdownContainer"] table.risk td {{ border: none !important; border-bottom: 1px solid {GRID} !important;
  background: transparent !important; }}
[data-testid="stMarkdownContainer"] table.risk th {{ font-size: .72rem; font-weight: 600; letter-spacing: .05em;
  text-transform: uppercase; color: {TEXT_2}; text-align: left; padding: 8px 10px; white-space: nowrap;
  border-bottom: 1px solid {BORDER} !important; }}
[data-testid="stMarkdownContainer"] table.risk td {{ padding: 11px 10px; color: {TEXT}; }}
[data-testid="stMarkdownContainer"] table.risk tr:last-child td {{ border-bottom: none !important; }}
table.risk th:first-child, table.risk td:first-child {{ padding-left: 0; }}
table.risk th:last-child, table.risk td:last-child {{ padding-left: 24px; }}
table.risk .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; font-size: .78rem; font-weight: 600; padding: 3px 10px;
        border-radius: 999px; background: {ACCENT_TINT}; color: {ACCENT_DARK}; width: fit-content; }}
.status {{ display: inline-flex; align-items: center; gap: 8px; font-weight: 650; font-size: 1.02rem; color: {TEXT}; }}
.status .dot {{ display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px;
               border-radius: 50%; color: #fff; font-size: .8rem; font-weight: 800; }}

/* two-step triage flow */
.step-note {{ color: {TEXT_2}; font-size: .86rem; margin: 8px 0 16px; }}
.step-note b {{ color: {TEXT}; font-weight: 650; }}
.quote-label {{ font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {TEXT_2}; }}
.quote {{ font-size: .98rem; color: {TEXT}; line-height: 1.5; margin: 4px 0 12px; }}

/* empty state + steps */
.steps {{ list-style: none; padding: 0; margin: 10px 0 4px; counter-reset: step; }}
.steps li {{ counter-increment: step; display: grid; grid-template-columns: 26px 1fr; gap: 10px; padding: 7px 0;
            font-size: .86rem; color: {TEXT_2}; line-height: 1.4; }}
.steps li::before {{ content: counter(step); width: 24px; height: 24px; border-radius: 50%; background: {ACCENT_TINT};
                    color: {ACCENT_DARK}; font-weight: 700; font-size: .78rem; display: flex; align-items: center; justify-content: center; }}
.steps b {{ color: {TEXT}; font-weight: 600; }}

/* what decided it: the complaint with each sentence shaded by its effect */
.why-text {{ font-size: .95rem; line-height: 2.05; color: {TEXT}; margin: 8px 0 12px; }}
.why-text .seg {{ border-radius: 4px; padding: 3px 2px; -webkit-box-decoration-break: clone; box-decoration-break: clone; }}
.legend-row {{ display: flex; gap: 18px; flex-wrap: wrap; font-size: .8rem; color: {TEXT_2}; margin: 2px 0 4px; }}
.legend-row .sw {{ display: inline-block; width: 16px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }}
.why-sum {{ font-size: .86rem; color: {TEXT_2}; line-height: 1.5; }}
.why-sum b {{ color: {TEXT}; font-weight: 600; }}

/* the agent's questions */
.ask {{ font-size: .92rem; color: {TEXT}; line-height: 1.5; margin: 6px 0 8px; }}
.ask b {{ font-weight: 650; }}

/* similar real complaints */
.sim-stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 2px 0 14px; }}
.sim-stat {{ border: 1px solid {BORDER}; border-radius: 14px; padding: 12px 14px; display: flex; flex-direction: column; gap: 6px; }}
.sim-stat .label {{ font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {TEXT_2}; }}
.sim-stat .v {{ font-size: 1.6rem; font-weight: 750; color: {TEXT}; font-variant-numeric: tabular-nums; line-height: 1.1; }}
.sim-stat .l {{ font-size: .8rem; color: {TEXT_2}; line-height: 1.35; }}
.tag {{ display: inline-block; font-size: .72rem; font-weight: 600; padding: 2px 8px; border-radius: 999px;
       background: #f1f0f6; color: {TEXT_2}; }}
.tag.relief {{ background: rgba(0,184,148,.16); color: #005a49; }}
.sim {{ display: grid; grid-template-columns: 24px 1fr; gap: 10px; border-top: 1px solid {GRID}; padding: 10px 0; }}
.sim .n {{ width: 22px; height: 22px; border-radius: 50%; border: 2px solid {ACCENT_DARK}; color: {TEXT}; font-size: .72rem;
          font-weight: 700; display: flex; align-items: center; justify-content: center; }}
.sim .meta {{ font-size: .76rem; color: {TEXT_2}; margin-bottom: 3px; }}
.sim .meta b {{ color: {TEXT}; font-weight: 600; }}
.sim .txt {{ font-size: .85rem; color: {TEXT}; line-height: 1.45; display: -webkit-box; -webkit-line-clamp: 3;
            -webkit-box-orient: vertical; overflow: hidden; }}
.sim .out {{ font-size: .76rem; margin-top: 6px; color: {TEXT_2}; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
</style>
"""

st.set_page_config(page_title="Complaint Triage", page_icon="📨", layout="wide")


@st.cache_data(ttl=3600, show_spinner=False)
def get(path: str):
    r = requests.get(f"{API_URL}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def get_table(name: str) -> pd.DataFrame:
    d = get(f"/eda/{name}")
    df = pd.DataFrame(d["rows"], columns=d["columns"])
    if "month" in df:
        df["month"] = pd.to_datetime(df["month"])
    return df


def post_triage(text: str, product: str | None, state: str | None, company: str | None = None) -> dict:
    r = requests.post(f"{API_URL}/triage", json={"text": text, "product": product, "state": state,
                                                 "company": company}, timeout=120)
    if r.status_code == 422:
        raise ValueError(r.json().get("detail"))
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def get_map() -> tuple[pd.DataFrame, int]:
    d = get("/complaint-map")
    df = pd.DataFrame(d["rows"], columns=d["columns"])
    df["hover"] = df["text"].map(lambda t: "<br>".join(textwrap.wrap(t, 60)))
    return df, d["per_product"]


e = html.escape


def short(name: str, n=44) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


KEEP_UPPER = {"LLC", "LP", "L.P.", "N.A.", "USA", "US", "U.S.", "TD", "FSB", "MOHELA", "AES/PHEAA", "PHEAA",
              "NA", "PNC", "BMO", "HSBC", "USAA", "SLM", "NFCU", "II", "III"}
BRAND_CASE = {"JPMORGAN": "JPMorgan", "TRANSUNION": "TransUnion", "LEXISNEXIS": "LexisNexis",
              "PAYPAL": "PayPal", "MONEYGRAM": "MoneyGram", "LENDINGCLUB": "LendingClub", "ONEMAIN": "OneMain"}
SMALL_WORDS = {"of", "and", "the", "for", "in", "on", "at", "by"}


def company_name(name: str) -> str:
    if not isinstance(name, str) or name != name.upper():
        return name
    words = []
    for i, w in enumerate(name.split(" ")):
        core = w.rstrip(",")
        tail = w[len(core):]
        if core in KEEP_UPPER:
            out = core
        elif core in BRAND_CASE:
            out = BRAND_CASE[core]
        elif i > 0 and core.lower() in SMALL_WORDS:
            out = core.lower()
        else:
            out = "-".join(p[:1] + p[1:].lower() for p in core.split("-"))
        words.append(out + tail)
    return " ".join(words)


def human(n: float) -> str:
    for div, suffix in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(n) >= div:
            return f"{n / div:.1f}{suffix}"
    return f"{n:,.0f}"


def page_head(eyebrow: str, title: str, text: str):
    st.markdown(f"<div class='page-head'><div class='eyebrow'>{e(eyebrow)}</div><h1>{e(title)}</h1>"
                f"<p>{text}</p></div>", unsafe_allow_html=True)


def card_head(title: str, sub: str | None = None):
    st.markdown(f"<div class='card-title'>{e(title)}</div>"
                + (f"<div class='card-sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


def chart_card(key: str, title: str, sub: str | None, fig: go.Figure, data: pd.DataFrame | None = None,
               column_config: dict | None = None):
    with st.container(key=f"card_{key}"):
        card_head(title, sub)
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=f"chart_{key}")
        if data is not None:
            with st.expander("View data", icon=":material/table:"):
                st.dataframe(data, width="stretch", hide_index=True, column_config=column_config)


def wrap(text: str, width: int = 18) -> str:
    return "<br>".join(textwrap.wrap(text, width)) or text


def product_treemap(p: pd.DataFrame) -> go.Figure:
    grand = p["Complaints"].sum()
    ids, labels, parents, values, names = [], [], [], [], []

    def add(items: pd.DataFrame, parent: str, depth: int):
        level_total = items["Complaints"].sum()
        small = items[items["Complaints"] / level_total < 0.05]
        if len(small) < 2:
            small = items.iloc[0:0]
        for _, row in items.drop(small.index).iterrows():
            ids.append(row["Product"]); labels.append(wrap(short(row["Product"], 30))); parents.append(parent)
            values.append(row["Complaints"]); names.append(row["Product"])
        if len(small):
            gid = f"group{depth}"
            ids.append(gid); labels.append("Other<br>products" if depth == 0 else "More<br>products"); parents.append(parent)
            values.append(small["Complaints"].sum()); names.append(f"{len(small)} smaller products")
            add(small, gid, depth + 1)

    add(p.sort_values("Complaints", ascending=False), "", 0)
    share = pd.Series(values) / grand
    ramp = RAMPS["violet"]
    steps = (((np.log10(share.clip(lower=1e-3)) + 3) / 3).clip(0.15, 1) * (len(ramp) - 1)).round().astype(int)
    colors = [ramp[k] for k in steps]
    text_colors = ["#fff" if k >= 4 else TEXT for k in steps]
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total", customdata=names,
        maxdepth=2, sort=True, textinfo="label+percent entry",
        marker=dict(colors=colors, line=dict(color="#fff", width=2), pad=dict(t=22, l=3, r=3, b=3)),
        textfont=dict(family=FONT, size=13, color=text_colors),
        pathbar=dict(visible=False),
        hovertemplate="<b>%{customdata}</b><br>%{value:,.0f} complaints · %{percentRoot:.1%} of all<extra></extra>"))
    fig = style(fig, 400)
    fig.update_layout(margin=dict(l=0, r=0, t=6, b=0))
    return fig


def card_head_with(title: str, ratio=(3, 2)):
    left, right = st.columns(ratio, vertical_alignment="center")
    with left:
        card_head(title)
    return right


def sparkline(values: list[float], color: str) -> str:
    vals = [v for v in values if pd.notna(v)]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1
    n = len(vals) - 1
    pts = [(i / n * 200, 36 - (v - lo) / span * 32) for i, v in enumerate(vals)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"0,40 {line} 200,40"
    return (f"<svg viewBox='0 0 200 40' preserveAspectRatio='none'><polygon points='{area}' fill='{color}' "
            f"fill-opacity='.12'/><polyline points='{line}' fill='none' stroke='{color}' stroke-width='2' "
            f"vector-effect='non-scaling-stroke' stroke-linejoin='round'/></svg>")


def tint(hex_color: str, alpha: float = .14) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def ramp_scale(name: str) -> list:
    ramp = RAMPS[name]
    return [[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)]


def style(fig: go.Figure, height=340) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=4, r=40, t=12, b=4), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12.5, color=TEXT_2),
        hoverlabel=dict(bgcolor="white", bordercolor=BORDER, font=dict(family=FONT, size=13, color=TEXT)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickcolor=AXIS, title=None)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=None)
    return fig


def hbar(df: pd.DataFrame, x: str, y: str, pct=False, height=None, decimals=0, xmax=None,
         color: str = ACCENT) -> go.Figure:
    df = df.sort_values(x)
    fmt = f".{decimals}%" if pct else ",.0f"
    labels = [f"{v:{fmt}}" if pct else human(v) for v in df[x]]
    fig = go.Figure(go.Bar(
        x=df[x], y=df[y], orientation="h", marker=dict(color=color, cornerradius=4),
        text=labels, textposition="outside", cliponaxis=False, textfont=dict(color=TEXT, size=12),
        hovertemplate="%{y}<br><b>%{x:" + (".1%" if pct else ",.0f") + "}</b><extra></extra>",
    ))
    fig.update_layout(bargap=0.42)
    fig.update_xaxes(showticklabels=False, showgrid=False, showline=False, ticks="",
                     range=[0, (xmax or (df[x].max() if len(df) else 1)) * 1.12])
    fig.update_yaxes(ticks="", showgrid=False, tickfont=dict(color=TEXT, size=12.5), ticksuffix="  ", automargin=True)
    return style(fig, height or max(220, 32 * len(df) + 40))


def explore_page():
    meta = get("/eda/meta")
    volume = get_table("volume")
    first, last = pd.Timestamp(meta["first_date"]), pd.Timestamp(meta["last_date"])

    page_head(
        "Data exploration", "The Consumer-Complaint Landscape",
        f"Consumer complaints submitted to the <b>CFPB</b> between <b>{first:%B %Y}</b> and <b>{last:%B %Y}</b>.")

    months = sorted(volume["month"].dt.strftime("%Y-%m").unique())
    def reset_filters():
        for k in ("f_months", "f_state", "f_products"):
            st.session_state.pop(k, None)

    with st.container(key="card_filters"):
        head, reset = st.columns([5, 1], vertical_alignment="center")
        with head:
            card_head("Filters")
        reset.button("Reset", icon=":material/restart_alt:", on_click=reset_filters, width="stretch",
                     type="tertiary")
        c1, c2 = st.columns([3, 1], gap="large")
        start, end = c1.select_slider("Date Range", options=months, value=(months[0], months[-1]), key="f_months",
                                      format_func=lambda m: pd.Timestamp(m).strftime("%b %Y"))
        state = c2.selectbox("State", ["All states"] + meta["states"], key="f_state")
        products = st.multiselect("Products", meta["products"], key="f_products", placeholder="All products")
    start, end = pd.Timestamp(start), pd.Timestamp(end)

    v = volume[(volume["month"] >= start) & (volume["month"] <= end)]
    if products:
        v = v[v["Product"].isin(products)]
    if state != "All states":
        v = v[v["State"] == state]
    if v.empty:
        st.info("No complaints match these filters.", icon=":material/filter_alt_off:")
        return

    total, known = v["complaints"].sum(), v["outcome_known"].sum()
    by_month = v.groupby("month")[["complaints", "outcome_known", "untimely", "relief", "days_to_company_sum"]].sum()
    full_months = by_month[by_month.index < last.to_period("M").to_timestamp()] if not last.is_month_end else by_month
    rated = full_months[full_months["outcome_known"] >= 20]
    kpis = [
        ("📨", ACCENT, "Complaints", human(total), f"{total:,} Filed in Range",
         list(full_months["complaints"])),
        ("⏱️", ORANGE, "Timely Response", f"{1 - v['untimely'].sum() / known:.1%}" if known else "n/a",
         "Company answered within 15 days", list(1 - rated["untimely"] / rated["outcome_known"])),
        ("🤝", AQUA, "Closed With Relief", f"{v['relief'].sum() / known:.1%}" if known else "n/a",
         "Monetary or non-monetary relief", list(rated["relief"] / rated["outcome_known"])),
        ("📬", ACCENT, "Days to Reach Company", f"{v['days_to_company_sum'].sum() / total:.1f}",
         "Average, CFPB to company", list(full_months["days_to_company_sum"] / full_months["complaints"])),
    ]
    st.markdown("<div class='kpis'>" + "".join(
        f"<div class='kpi' title='Monthly trend over the selected period'><div class='kpi-top'>"
        f"<span class='kpi-icon' style='background:{tint(c)}'>{icon}</span><span class='label'>{e(a)}</span></div>"
        f"<div class='value'>{e(b)}</div><div class='sub'>{e(d)}</div>{sparkline(series, c)}</div>"
        for icon, c, a, b, d, series in kpis) + "</div>", unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="medium")
    with left, st.container(key="card_trend"):
        gran = card_head_with("Complaint Volume Over Time").segmented_control(
            "Granularity", ["Month", "Quarter", "Year"], default="Month", key="gran",
            label_visibility="collapsed") or "Month"
        freq = {"Month": "M", "Quarter": "Q", "Year": "Y"}[gran]
        hover_fmt = {"Month": "%B %Y", "Quarter": "Q%q %Y", "Year": "%Y"}[gran]
        period = v["month"].dt.to_period(freq).dt.to_timestamp()
        m = v.groupby(period)["complaints"].sum().rename("Complaints").rename_axis("period").reset_index()
        range_end = min(last, end + pd.offsets.MonthEnd(0))
        last_period = range_end.to_period(freq)
        partial = last_period.to_timestamp() if range_end.normalize() < last_period.end_time.normalize() else None
        full = m[m["period"] != partial]
        fig = go.Figure(go.Scatter(
            x=full["period"], y=full["Complaints"], mode="lines+markers" if gran != "Month" else "lines",
            line=dict(color=ACCENT, width=2, shape="spline", smoothing=0.4), marker=dict(size=8, color=ACCENT),
            fill="tozeroy", fillcolor=tint(ACCENT, .10), hovertemplate="%{y:,.0f} complaints<extra></extra>"))
        if partial is not None and partial in set(m["period"]) and len(full):
            tail = pd.concat([full.tail(1), m[m["period"] == partial]])
            fig.add_trace(go.Scatter(
                x=tail["period"], y=tail["Complaints"], mode="lines+markers",
                line=dict(color=ACCENT, width=2, dash="dot"), marker=dict(size=[0, 8], color=ACCENT),
                hovertemplate="%{y:,.0f} complaints (in progress)<extra></extra>"))
            fig.add_annotation(x=partial, y=tail["Complaints"].iloc[-1], text="In progress",
                               showarrow=False, xanchor="right", xshift=-8, font=dict(size=11, color=TEXT_2))
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(showgrid=False, showline=True, hoverformat=hover_fmt)
        fig.update_yaxes(tickformat="~s", rangemode="tozero")
        st.plotly_chart(style(fig, 330), width="stretch", config=PLOT_CONFIG, key="chart_trend")
        with st.expander("View data", icon=":material/table:"):
            st.dataframe(m.assign(period=m["period"].dt.strftime("%Y-%m")).round(0), width="stretch", hide_index=True,
                         column_config={"Complaints": st.column_config.NumberColumn(format="localized")})

    with right, st.container(key="card_map"):
        card_head("Across the States")
        metric = st.segmented_control(
            "Map metric", ["Complaints", "Late rate", "Relief rate"], default="Complaints", key="map_metric",
            label_visibility="collapsed") or "Complaints"
        g = v[v["State"] != "Other/Unknown"].groupby("State")[["complaints", "outcome_known", "untimely", "relief"]].sum()
        if metric == "Complaints":
            z, ramp, fmt, cb = g["complaints"], "violet", "%{z:,.0f} complaints", "~s"
        else:
            g = g[g["outcome_known"] >= 30]
            col = "untimely" if metric == "Late rate" else "relief"
            z = g[col] / g["outcome_known"]
            ramp, cb = ("orange" if metric == "Late rate" else "aqua"), ".1%"
            fmt = "%{z:.1%} " + ("answered late" if metric == "Late rate" else "closed with relief")
        fig = go.Figure(go.Choropleth(
            locations=z.index, z=z.values, locationmode="USA-states", colorscale=ramp_scale(ramp),
            marker_line_color="white", marker_line_width=0.8,
            colorbar=dict(thickness=10, len=0.7, tickformat=cb, outlinewidth=0, tickfont=dict(color=TEXT_2)),
            hovertemplate="<b>%{location}</b><br>" + fmt + "<extra></extra>"))
        fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", showlakes=False)
        st.plotly_chart(style(fig, 330), width="stretch", config=PLOT_CONFIG, key="chart_map")
        with st.expander("View data", icon=":material/table:"):
            st.dataframe(z.rename(metric).sort_values(ascending=False).reset_index(), width="stretch", hide_index=True,
                         column_config={metric: st.column_config.NumberColumn(
                             format="localized" if metric == "Complaints" else "percent")})

    left, right = st.columns(2, gap="medium")
    with left:
        p = v.groupby("Product")["complaints"].sum().rename("Complaints").reset_index()
        fig = product_treemap(p)
        chart_card("products", "Product Mix", "Click a group to zoom in; click its header to zoom back out.", fig,
                   p[["Product", "Complaints"]].sort_values("Complaints", ascending=False).round(0),
                   {"Complaints": st.column_config.NumberColumn(format="localized")})
    with right:
        o = v.groupby("Product")[["untimely", "outcome_known"]].sum()
        o = o[o["outcome_known"] >= 30]
        o = (o["untimely"] / o["outcome_known"]).rename("Late response rate").reset_index()
        o["label"] = o["Product"].map(short)
        chart_card("late", "Late Responses by Product", None,
                   hbar(o, "Late response rate", "label", pct=True, decimals=1, color=ORANGE, height=380),
                   o[["Product", "Late response rate"]].sort_values("Late response rate", ascending=False)
                   .assign(**{"Late response rate": lambda d: d["Late response rate"] * 100}),
                   {"Late response rate": st.column_config.NumberColumn(format="%.2f%%")})

    with st.container(key="card_leaders"):
        h, c1, c2 = st.columns([3, 2, 2], vertical_alignment="center", gap="medium")
        with h:
            card_head("Leaderboard")
        kind = c1.segmented_control("Show", ["Issues", "Companies"], default="Companies", key="leader_kind",
                                    label_visibility="collapsed") or "Companies"
        top_n = c2.slider("Number shown", 5, 20, 10, key="leader_n", format="Top %d", label_visibility="collapsed")
        label = "Issue" if kind == "Issues" else "Company"
        t = get_table("issues" if kind == "Issues" else "companies")
        if products:
            t = t[t["Product"].isin(products)]
        t = (t.groupby(label)["complaints"].sum().nlargest(top_n)
             .rename("Complaints").reset_index())
        if label == "Company":
            t[label] = t[label].map(company_name)
        t["label"] = t[label].map(lambda n: short(n, 60))
        st.plotly_chart(hbar(t, "Complaints", "label"), width="stretch", config=PLOT_CONFIG, key="chart_leaders")
        with st.expander("View data", icon=":material/table:"):
            st.dataframe(t[[label, "Complaints"]].round(0), width="stretch", hide_index=True,
                         column_config={"Complaints": st.column_config.NumberColumn(format="localized")})


def level_of(p: float) -> str:
    return "high" if p >= 0.8 else "medium" if p >= 0.5 else "low"


def pct(p: float, decimals=0) -> str:
    floor = 0.5 / 10 ** (decimals + 2)
    if 0 < p < floor:
        return f"<{1 / 10 ** decimals:g}%"
    if 1 - floor <= p < 1:
        return f">{100 - 1 / 10 ** decimals:g}%"
    return f"{p:.{decimals}%}"


def confidence_text(p: float, level: str | None = None) -> str:
    return f"{(level or level_of(p)).capitalize()} confidence · {pct(p)}"


def meter(p: float, color: str = ACCENT) -> str:
    return (f"<div class='meter'><span style='width:{max(2, min(100, p * 100)):.0f}%;background:{color}'></span></div>")


def tile(label: str, value_html: str, p: float, sub: str, *, title: str = "", extra: str | None = None,
         note: str | None = None, color: str = ACCENT) -> str:
    return ("<div class='tile'>"
            f"<div class='label'>{e(label)}</div>"
            f"<div class='value' title='{e(title)}'>{value_html}</div>"
            f"{meter(p, color)}<div class='sub'>{sub}</div>"
            + (f"<div class='extra'>{extra}</div>" if extra else "")
            + (f"<div class='note'>⚠ {e(note)}</div>" if note else "")
            + "</div>")


def bar_rows(rows: list[tuple[str, float]], cls: str = "") -> str:
    return f"<div class='bars {cls}'>" + "".join(
        f"<div class='bar-row' title='{e(label)}: {p:.1%}'><div class='bar-label'>{e(label)}</div>"
        f"<div class='bar-track'><span style='width:{max(0.4, p * 100):.1f}%'></span></div>"
        f"<div class='bar-value'>{pct(p)}</div></div>" for label, p in rows) + "</div>"


def section(title: str, muted: str = "") -> str:
    return f"<div class='sec'>{e(title)}" + (f" <span>{e(muted)}</span>" if muted else "") + "</div>"


def timely_status(p_untimely: float):
    if p_untimely < 0.02:
        return "good", "Likely on time"
    if p_untimely < 0.2:
        return "warning", "Some risk of delay"
    if p_untimely < 0.5:
        return "serious", "High risk of delay"
    return "critical", "Likely late"


def status_html(level: str, label: str) -> str:
    color, icon = STATUS[level]
    return f"<span class='status'><span class='dot' style='background:{color}'>{icon}</span>{e(label)}</span>"


def emotion_radar(probs: dict) -> go.Figure:
    order = ["anger", "disgust", "fear", "sadness", "surprise", "joy", "neutral"]
    labels = [f"{EMOTION_EMOJI.get(k, '')} {k.capitalize()}" for k in order]
    vals = [probs.get(k, 0) for k in order]
    fig = go.Figure(go.Scatterpolar(
        r=vals + vals[:1], theta=labels + labels[:1], fill="toself", fillcolor=tint(ACCENT, .18),
        line=dict(color=ACCENT, width=2), marker=dict(size=7, color=ACCENT),
        hovertemplate="%{theta}: %{r:.0%}<extra></extra>"))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                 radialaxis=dict(range=[0, 1], tickformat=".0%", tickvals=[.25, .5, .75, 1],
                                                 gridcolor=GRID, linecolor=GRID, tickfont=dict(size=10, color=TEXT_2)),
                                 angularaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(size=12, color=TEXT))))
    fig = style(fig, 320)
    fig.update_layout(margin=dict(l=40, r=40, t=20, b=20))
    return fig


def tone_bar(probs: dict) -> go.Figure:
    parts = [("Negative", probs.get("negative", 0), ORANGE), ("Neutral", probs.get("neutral", 0), NEUTRAL),
             ("Positive", probs.get("positive", 0), AQUA)]
    fig = go.Figure([go.Bar(x=[p], y=[""], orientation="h", name=f"{n} {p:.0%}", marker=dict(color=c, line=dict(color="#fff", width=2)),
                            hovertemplate=f"{n}: {p:.1%}<extra></extra>") for n, p, c in parts])
    fig.update_layout(barmode="stack", bargap=0.1,
                      legend=dict(orientation="h", y=-0.5, x=0, traceorder="normal", font=dict(color=TEXT)))
    fig = style(fig, 96)
    fig.update_layout(showlegend=True, margin=dict(l=0, r=0, t=4, b=4))
    fig.update_xaxes(range=[0, 1], showticklabels=False, showgrid=False, showline=False, ticks="")
    fig.update_yaxes(showticklabels=False)
    return fig


def risk_gauge(p_late: float, base_rate: float) -> go.Figure:
    level, _ = timely_status(p_late)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=p_late * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=34, color=TEXT)),
        delta=dict(reference=base_rate * 100, valueformat=".1f", suffix=" pts vs. average",
                   increasing=dict(color=STATUS["critical"][0]), decreasing=dict(color=STATUS["good"][0])),
        title=dict(text="Chance of a late answer", font=dict(size=13, color=TEXT_2)),
        gauge=dict(
            axis=dict(range=[0, 100], ticksuffix="%", tickvals=[0, 20, 50, 100], tickfont=dict(size=10, color=TEXT_2)),
            bar=dict(color=STATUS[level][0], thickness=0.32), bgcolor="#fff", borderwidth=0,
            steps=[dict(range=[lo, hi], color=tint(STATUS[k][0], .16)) for k, lo, hi in
                   [("good", 0, 2), ("warning", 2, 20), ("serious", 20, 50), ("critical", 50, 100)]])))
    fig = style(fig, 250)
    fig.update_layout(margin=dict(l=24, r=24, t=40, b=8))
    return fig


def use_example():
    choice = st.session_state.get("example")
    if choice:
        st.session_state["complaint_text"] = EXAMPLES[choice]


def go_to(view: str):
    st.session_state["view"] = view


def keep_draft(widget_key: str, default):
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state.get(f"draft_{widget_key}", default)


def stepper(view: str, has_result: bool):
    c1, c2, _ = st.columns([1.3, 1.3, 4], gap="small")
    c1.button("1 · Your Complaint", icon=":material/edit_note:", width="stretch", on_click=go_to, args=("input",),
              type="primary" if view == "input" else "secondary")
    c2.button("2 · Triage Report", icon=":material/assignment:", width="stretch", on_click=go_to, args=("report",),
              type="primary" if view == "report" else "secondary", disabled=not has_result)


def triage_page():
    options = get("/options")
    page_head(
        "AI triage agent", "File a Consumer Complaint",
        "Describe a financial issue in your own words. The agent <b>classifies the complaint</b>, identifies the "
        "<b>responsible company</b>, estimates the likelihood of a <b>timely response</b>, and describes the "
        "complaint's <b>tone</b>.")
    r = st.session_state.get("result")
    view = st.session_state.get("view", "input") if r else "input"
    stepper(view, r is not None)
    if view == "input":
        complaint_step(options)
    else:
        report_step(r)


def complaint_step(options: dict):
    st.markdown("<div class='step-note'><b>For the consumer:</b> describe what happened and submit it.</div>",
                unsafe_allow_html=True)
    keep_draft("complaint_text", "")
    keep_draft("in_product", "Let the agent decide")
    keep_draft("in_state", "Not given")
    keep_draft("in_company", NO_COMPANY)
    companies = get("/companies")["companies"]
    left, right = st.columns([7, 5], gap="large")
    with left:
        with st.container(key="card_input"):
            card_head("Your Complaint", "Start from an example or write your own.")
            st.pills("Examples", list(EXAMPLES), key="example", on_change=use_example, label_visibility="collapsed")
            text = st.text_area("Complaint", key="complaint_text", height=190, max_chars=5000,
                                label_visibility="collapsed",
                                placeholder="e.g. My bank charged me overdraft fees even though my deposit had cleared…")
            company = st.selectbox("Company (Optional)", [NO_COMPANY] + companies, key="in_company",
                                   format_func=lambda c: c if c == NO_COMPANY else company_name(c),
                                   help="Naming the company gives the most reliable route. Type to search.")
            c1, c2 = st.columns(2)
            product = c1.selectbox("Product (Optional)", ["Let the agent decide"] + options["products"], key="in_product")
            state = c2.selectbox("State (Optional)", ["Not given"] + options["states"], key="in_state")
            clicked = st.button("Submit Complaint", type="primary", icon=":material/send:", width="stretch",
                                disabled=len(text.strip()) < 10)
            for k in ("complaint_text", "in_product", "in_state", "in_company"):
                st.session_state[f"draft_{k}"] = st.session_state[k]
            if clicked:
                try:
                    with st.status("Analyzing your complaint…", expanded=True) as status:
                        st.write("Reading your complaint and finding its category, company, response risk and tone…")
                        st.session_state["result"] = post_triage(
                            text, None if product == "Let the agent decide" else product,
                            None if state == "Not given" else state,
                            None if company == NO_COMPANY else company)
                        status.update(label="Analysis complete", state="complete")
                    st.session_state["view"] = "report"
                    st.rerun()
                except ValueError as err:
                    st.error(f"The server rejected the request: {err}", icon=":material/error:")
                except requests.RequestException:
                    st.error(f"Could not reach the triage server at {API_URL}. Is it running?",
                             icon=":material/cloud_off:")
    with right:
        with st.container(key="card_how"):
            card_head("How It Works")
            st.markdown(
                "<ol class='steps'>"
                "<li><span><b>Describe the issue</b>: explain what happened in plain language. "
                "No forms or technical terms are required.</span></li>"
                "<li><span><b>Classification</b>: the complaint is assigned to the relevant product, "
                "sub-product and issue category.</span></li>"
                "<li><span><b>Routing</b>: the complaint is directed to the responsible company. Naming the "
                "company, in the text or in the field, ensures the most accurate routing.</span></li>"
                "<li><span><b>Assessment</b>: you receive an estimate of the likelihood of a timely response, "
                "along with an analysis of the complaint's tone.</span></li>"
                "<li><span><b>Explanation</b>: see which sentences decided the result and the most similar real "
                "complaints. When the agent is unsure, it asks you.</span></li></ol>", unsafe_allow_html=True)


def report_step(r: dict):
    st.markdown("<div class='step-note'><b>For the business:</b> routing, response risk and customer tone.</div>",
                unsafe_allow_html=True)
    given = r.get("input", {})
    meta = " · ".join(x for x in [given.get("product"), given.get("state")] if x)
    with st.container(key="card_submitted"):
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        with c1:
            st.markdown("<div class='quote-label'>Complaint received</div>"
                        f"<div class='quote'>“{e(short(given.get('text', ''), 320))}”</div>"
                        + (f"<div class='card-sub'>{e(meta)}</div>" if meta else ""), unsafe_allow_html=True)
        c2.button("New complaint", icon=":material/add:", width="stretch", on_click=go_to, args=("input",))
    ask_card(r)
    triage_result(r)
    similar_card(r)
    with st.container(key="card_feedback"):
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        with c1:
            card_head("Was this triage accurate?", "Your feedback helps us judge how well the routing works.")
        c2.feedback("thumbs", key=f"fb_{hash(given.get('text', ''))}",
                    on_change=lambda: st.toast("Thanks for the feedback!", icon="🙌"))


def triage_result(r: dict):
    pr, sp, iss, co = r["product"], r["sub_product"], r["issue"], r["company"]
    tr, se = r["timely_response"], r["sentiment"]
    level, label = timely_status(tr["untimely_probability"])
    named = co["source"] != "predicted_from_issue"
    by_user = co["source"] == "given_by_user"
    quality = r.get("model_quality", {})
    guess_rate = quality.get("company_routing", {}).get("real_top1_not_named")

    with st.container(key="card_verdict"):
        st.markdown(
            "<div class='verdict'><div><div class='to'>Route to</div>"
            f"<div class='company'>{e(company_name(co['value']))}</div></div>"
            f"<span class='chip'>{'Chosen by you' if by_user else 'Named in the complaint' if named else 'Predicted from the issue'}</span>"
            f"<span style='margin-left:auto'>{status_html(level, label)}</span></div>"
            f"<div class='crumbs'><b>{e(pr['value'])}</b><span class='sep'>›</span>{e(sp['value'])}"
            f"<span class='sep'>›</span>{e(iss['value'])}</div>",
            unsafe_allow_html=True)

        if pr["given_by_user"]:
            prod = tile("Product Area", e(pr["value"]), 1.0, "Chosen by you", title=pr["value"])
        else:
            prod = tile("Product Area", e(pr["value"]), pr["probability"],
                        confidence_text(pr["probability"], pr["confidence"]), title=pr["value"],
                        note="Unsure: check the alternatives below or choose the product yourself."
                        if pr["confidence"] == "low" else None)
        if named:
            comp = tile("Company", e(company_name(co["value"])), 1.0,
                        "Chosen by you" if by_user else "Named in the complaint",
                        title=company_name(co["value"]))
        else:
            comp = tile("Company", e(company_name(co["value"])), co["probability"],
                        f"Predicted · {pct(co['probability'])} of similar complaints", title=company_name(co["value"]),
                        note=("No company named: a best guess"
                              + (f", right {guess_rate:.0%} of the time on real complaints" if guess_rate else "")
                              + ". Name it for a reliable route."))
        emoji = EMOTION_EMOJI.get(se["emotion"], "")
        tiles = [
            prod,
            tile("Sub-Product", e(sp["value"]), sp["probability"], confidence_text(sp["probability"], sp["confidence"]),
                 title=sp["value"]),
            tile("Issue", e(iss["value"]), iss["probability"], confidence_text(iss["probability"], iss["confidence"]),
                 title=iss["value"]),
            comp,
            tile("Timely Response", status_html(level, label), tr["timely_probability"],
                 f"On-time chance · {pct(tr['timely_probability'], 1)}", color=STATUS[level][0],
                 note=None if named else "Averaged over the likely companies, so it shares the routing uncertainty."),
            tile("Customer Tone", f"{emoji} {e(se['sentiment'].capitalize())} · {e(se['emotion'].capitalize())}",
                 se["sentiment_confidence"], "How the wording reads, not a verified label"),
        ]
        st.markdown("<div class='tiles'>" + "".join(tiles) + "</div>", unsafe_allow_html=True)

    with st.container(key="card_details"):
        card_head("Why the Agent Thinks So")
        t0, t1, t2, t3 = st.tabs(["What Decided It", "Alternatives", "Tone", "Late-Response Risk"])
        with t0:
            why_tab(r)
        with t1:
            parts = []
            if not pr["given_by_user"]:
                parts.append(section("Product") + bar_rows([(a["product"], a["probability"]) for a in pr["alternatives"]]))
            parts.append(section("Issue", f"within {pr['value']}")
                         + bar_rows([(a["issue"], a["probability"]) for a in iss["alternatives"]]))
            if not named:
                parts.append(section("Company") + bar_rows(
                    [(company_name(a["company"]), a["probability"]) for a in co["alternatives"]]))
            st.markdown("".join(parts), unsafe_allow_html=True)
        with t2:
            c1, c2 = st.columns([1, 1], gap="large")
            with c1:
                st.markdown(section("Emotion Profile"), unsafe_allow_html=True)
                st.plotly_chart(emotion_radar(se["emotion_probabilities"]), width="stretch", config=PLOT_CONFIG)
            with c2:
                st.markdown(section("Overall Tone"), unsafe_allow_html=True)
                st.plotly_chart(tone_bar(se["sentiment_probabilities"]), width="stretch", config=PLOT_CONFIG)
                emo = sorted(se["emotion_probabilities"].items(), key=lambda kv: -kv[1])[:3]
                st.markdown(section("Strongest Emotions")
                            + bar_rows([(f"{EMOTION_EMOJI.get(k, '')} {k.capitalize()}", v) for k, v in emo], "narrow"),
                            unsafe_allow_html=True)
        with t3:
            g, t = st.columns([2, 3], gap="large", vertical_alignment="center")
            g.plotly_chart(risk_gauge(tr["untimely_probability"], r["model_quality"]["timely_response"]["base_rate"]),
                           width="stretch", config=PLOT_CONFIG)
            rows = "".join(
                f"<tr><td>{e(company_name(c['company']))}</td>"
                f"<td class='num'>{pct(c['company_probability'], 1)}</td>"
                f"<td class='num'>{pct(c['untimely_probability'], 1)}</td>"
                f"<td class='num'>{pct(c['company_recent_untimely_rate'], 1)}</td></tr>"
                for c in tr["by_company"])
            t.markdown(
                "<table class='risk'><colgroup><col style='width:40%'><col style='width:20%'><col style='width:18%'>"
                "<col style='width:22%'></colgroup><thead><tr><th>Company</th><th class='num'>Likelihood</th>"
                "<th class='num'>Late Risk</th><th class='num'>Recent Late Rate</th></tr></thead>"
                f"<tbody>{rows}</tbody></table>", unsafe_allow_html=True)


NO_COMPANY = "Let the agent find it"
ASK_PRODUCT_BELOW = 0.7


def rerun_with(**changes):
    given = dict(st.session_state["result"].get("input", {}))
    given.update(changes)
    try:
        st.session_state["result"] = post_triage(given["text"], given.get("product"), given.get("state"),
                                                 given.get("company"))
        if changes.get("product"):
            st.session_state["draft_in_product"] = changes["product"]
        if changes.get("company"):
            st.session_state["draft_in_company"] = changes["company"]
    except (ValueError, requests.RequestException) as err:
        st.session_state["ask_error"] = str(err)
    st.session_state.pop("ask_company", None)


def ask_card(r: dict):
    pr, co = r["product"], r["company"]
    ask_company = co["source"] == "predicted_from_issue"
    alts = [a["product"] for a in pr["alternatives"][:3] if a["probability"] >= 0.05]
    ask_product = not pr["given_by_user"] and pr["probability"] < ASK_PRODUCT_BELOW and len(alts) > 1
    if not (ask_company or ask_product):
        return
    with st.container(key="card_ask"):
        card_head("The Agent Has a Question", "Answering updates the report below.")
        if err := st.session_state.pop("ask_error", None):
            st.error(f"Could not update the report: {err}", icon=":material/error:")
        if ask_product:
            st.markdown(f"<div class='ask'>I'm only <b>{pct(pr['probability'])}</b> sure about the product. "
                        "Which one fits best?</div>", unsafe_allow_html=True)
            for col, a in zip(st.columns(3), alts):
                col.button(a, key=f"ask_p_{a}", width="stretch", on_click=rerun_with, kwargs={"product": a})
        if ask_company:
            st.markdown(f"<div class='ask'>Which company is this about? My best guess is "
                        f"<b>{e(company_name(co['value']))}</b>.</div>", unsafe_allow_html=True)
            c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
            choice = c1.selectbox("Company", get("/companies")["companies"], index=None, key="ask_company",
                                  placeholder="Type to search for the company…", format_func=company_name,
                                  label_visibility="collapsed")
            c2.button("Update report", type="primary", icon=":material/refresh:", width="stretch",
                      disabled=choice is None, on_click=rerun_with, kwargs={"company": choice})


def why_html(expl: dict, key: str) -> str:
    segs = expl["segments"]
    top = max(0.05, max(abs(g[key]) for g in segs))
    spans = []
    for g in segs:
        v = g[key]
        alpha = 0 if abs(v) < 0.01 else 0.12 + 0.5 * min(1, abs(v) / top)
        bg = "transparent" if alpha == 0 else tint(ACCENT if v > 0 else ORANGE, alpha)
        spans.append(f"<span class='seg' style='background:{bg}' title='{v * 100:+.0f} points'>{e(g['text'])}</span>")
    return "<div class='why-text'>" + " ".join(spans) + "</div>"


def why_tab(r: dict):
    expl = r.get("explanation")
    if not expl:
        st.caption("No explanation available.")
        return
    which = st.segmented_control("Explain", ["Product", "Issue"], default="Product", key="why_which",
                                 label_visibility="collapsed") or "Product"
    key = "product_effect" if which == "Product" else "issue_effect"
    target = expl["product"] if which == "Product" else expl["issue"]
    p = expl.get("product_probability" if which == "Product" else "issue_probability")
    st.markdown(
        "<div class='legend-row'>"
        f"<span><span class='sw' style='background:{tint(ACCENT, .5)}'></span>Points toward <b>{e(target)}</b></span>"
        f"<span><span class='sw' style='background:{tint(ORANGE, .5)}'></span>Points away from it</span>"
        "<span><span class='sw' style='border:1px solid " + GRID + "'></span>Little effect</span></div>"
        + why_html(expl, key), unsafe_allow_html=True)
    segs = expl["segments"]
    if len(segs) > 1:
        best = max(segs, key=lambda g: g[key])
        st.markdown(
            f"<div class='why-sum'>From the text alone the model gives <b>{e(target)}</b> {pct(p or 0)}. "
            f"Removing “{e(short(best['text'], 90))}” would lower that by <b>{best[key] * 100:.0f} points</b>, "
            "more than any other part. Hover over a sentence for its effect.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='why-sum'>The complaint is too short to split into parts.</div>", unsafe_allow_html=True)


def complaint_map_fig(points: pd.DataFrame, product: str, sim: dict) -> go.Figure:
    same = points["product"] == product
    hover = "<b>%{customdata[0]}</b><br>%{customdata[1]}<br><span style='color:#666'>%{customdata[2]}</span><extra></extra>"
    fig = go.Figure()
    for mask, name, color, opacity in [(~same, "Other products", NEUTRAL, .5),
                                       (same, f"{short(product, 40)}", ACCENT, .6)]:
        d = points[mask]
        fig.add_trace(go.Scattergl(x=d["x"], y=d["y"], mode="markers", name=name,
                                   marker=dict(color=color, size=5, opacity=opacity),
                                   customdata=d[["product", "issue", "hover"]], hovertemplate=hover))
    nd = pd.DataFrame(sim["similar"][:5])
    nd["hover"] = nd["text"].map(lambda t: "<br>".join(textwrap.wrap(t[:110], 60)))
    fig.add_trace(go.Scatter(x=nd["x"], y=nd["y"], mode="markers+text", name="Most similar (numbered)",
                             text=[str(i + 1) for i in range(len(nd))], textfont=dict(size=10, color=TEXT),
                             marker=dict(size=18, color="#fff", line=dict(color=ACCENT_DARK, width=2)),
                             customdata=nd[["product", "issue", "hover"]], hovertemplate=hover))
    fig.add_trace(go.Scatter(x=[sim["x"]], y=[sim["y"]], mode="markers", name="Your complaint",
                             marker=dict(symbol="star", size=24, color=TEXT, line=dict(color="#fff", width=2)),
                             hovertemplate="<b>Your complaint</b><extra></extra>"))
    fig.add_annotation(x=sim["x"], y=sim["y"], text="<b>Your complaint</b>", showarrow=True, arrowhead=0,
                       ax=40, ay=-34, font=dict(size=12, color=TEXT), bgcolor="rgba(255,255,255,.85)",
                       arrowcolor=TEXT_2)
    fig = style(fig, 640)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.04, x=0, font=dict(color=TEXT)),
                      margin=dict(l=0, r=0, t=8, b=8), hovermode="closest")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def similar_card(r: dict):
    sim = r.get("similar")
    if not sim:
        return
    try:
        points, _ = get_map()
    except requests.RequestException:
        return
    product = r["product"]["value"]
    pool = sim.get("pool_size", len(points))
    with st.container(key="card_similar"):
        card_head("Where Your Complaint Sits",
                  f"Your complaint (the star) among {len(points):,} real CFPB complaints.")
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.plotly_chart(complaint_map_fig(points, product, sim), width="stretch", config=PLOT_CONFIG)
        with right:
            n = len(sim["similar"])
            relief = sim.get("relief_count", round(sim["relief_rate"] * n))
            timely = sim.get("timely_count", round(sim["timely_rate"] * n))
            st.markdown(
                "<div class='sim-stats'>"
                f"<div class='sim-stat'><div class='label'>Got Relief</div><div class='v'>{pct(sim['relief_rate'])}</div>"
                f"{meter(sim['relief_rate'], AQUA)}<div class='l'>{relief} of {n} similar complaints</div></div>"
                f"<div class='sim-stat'><div class='label'>Answered on Time</div><div class='v'>{pct(sim['timely_rate'])}</div>"
                f"{meter(sim['timely_rate'])}<div class='l'>{timely} of {n} similar complaints</div></div></div>"
                + section("Complaints Like Yours", f"closest of {pool:,} real complaints")
                + "".join(
                    f"<div class='sim'><div class='n'>{i + 1}</div><div>"
                    f"<div class='meta'><b>{e(s['product'])}</b> · {e(s['issue'])}</div>"
                    f"<div class='txt'>{e(s['text'])}</div>"
                    f"<div class='out'><span class='tag{' relief' if s['relief'] else ''}'>{e(s['response'])}</span>"
                    f"<span>{e(company_name(s['company']))} · {e(s['date'][:4])}</span></div>"
                    "</div></div>" for i, s in enumerate(sim["similar"][:5])),
                unsafe_allow_html=True)


st.markdown(CSS, unsafe_allow_html=True)
st.logo(str(ASSETS / "logo.svg"), size="large")
try:
    get("/health")
except requests.RequestException:
    st.error(f"Can't reach the API at {API_URL}. Start it from the repository root with "
             "`uvicorn server.main:app --port 8000`, then reload this page.", icon=":material/cloud_off:")
    st.stop()

page = st.navigation([
    st.Page(explore_page, title="Data Exploration", icon=":material/monitoring:", url_path="explore", default=True),
    st.Page(triage_page, title="AI Triage Agent", icon=":material/smart_toy:", url_path="triage"),
], position="top")
page.run()
