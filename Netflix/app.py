import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
ENGINE = BASE / "src" / "retention_engine.py"

BUCKET_LABELS = ["0-7d", "8-14d", "15-30d", "30d+"]
TABLE_COLS = [
    "customer_id", "subscription_type", "last_login_days",
    "favorite_genre", "risk_score", "recommended_action", "mrr_at_risk",
]

st.set_page_config(page_title="OTT Retention Engine", layout="wide")


@st.cache_data
def load_users() -> pd.DataFrame:
    return pd.read_csv(OUT / "scored_users.csv")


@st.cache_data
def load_summary() -> dict:
    with open(OUT / "summary_metrics.json", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        data = data[0] if data else {}
    return data if isinstance(data, dict) else {}


@st.cache_data
def load_playbook() -> dict:
    with open(OUT / "retention_playbook.json", encoding="utf-8") as f:
        return json.load(f)


def pick(d: dict, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def title(key: str) -> str:
    return str(key).replace("_", " ").title()


def render(value):
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, (dict, list)):
                st.markdown(f"**{title(k)}**")
                render(v)
            else:
                st.markdown(f"**{title(k)}:** {v}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                render(item)
            else:
                st.markdown(f"- {item}")
    else:
        st.write(value)


# ---------- Sidebar: engine re-run ----------
st.sidebar.header("Controls")
if st.sidebar.button("Re-run retention engine", use_container_width=True):
    with st.spinner("Running src/retention_engine.py ..."):
        try:
            proc = subprocess.run(
                [sys.executable, str(ENGINE)],
                capture_output=True, text=True, cwd=BASE, timeout=900,
            )
            if proc.returncode == 0:
                st.cache_data.clear()
                st.sidebar.success("Engine finished. Reloading data.")
                st.rerun()
            else:
                st.sidebar.error("Engine failed.")
                st.sidebar.code((proc.stderr or proc.stdout)[-1500:])
        except subprocess.TimeoutExpired:
            st.sidebar.error("Engine timed out after 15 minutes.")

# ---------- Load data ----------
try:
    users = load_users()
    summary = load_summary()
except FileNotFoundError as e:
    st.error(f"Missing output file: {e.filename}. Run the engine first.")
    st.stop()

try:
    playbook_data = load_playbook()
except FileNotFoundError:
    playbook_data = None

# ---------- Sidebar: filters ----------
st.sidebar.header("Filters")
df = users.copy()
for col in ["subscription_type", "region", "risk_tier", "recommended_action"]:
    if col in df.columns:
        options = sorted(df[col].dropna().astype(str).unique())
        chosen = st.sidebar.multiselect(title(col), options, default=options)
        df = df[df[col].astype(str).isin(chosen)]

# ---------- KPIs ----------
st.title("OTT Retention Engine")

total_users = len(df)
churn_rate = df["churned"].mean() * 100 if "churned" in df.columns and total_users else 0.0
mrr_risk = df["mrr_at_risk"].sum() if "mrr_at_risk" in df.columns else 0.0

save_rate = pick(summary, ["save_rate_assumption"], 0.25)
if "projected_mrr_saved" in df.columns:
    mrr_saved = df["projected_mrr_saved"].sum()
elif {"recommended_action", "mrr_at_risk"}.issubset(df.columns):
    mrr_saved = df.loc[
        df["recommended_action"] != "No Intervention (Monitor)", "mrr_at_risk"
    ].sum() * save_rate
else:
    mrr_saved = pick(summary, ["projected_mrr_saved", "projected_mrr_saved_usd"], 0.0)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Users", f"{total_users:,}")
k2.metric("Churn Rate", f"{churn_rate:.2f}%")
k3.metric("MRR at Risk", f"${mrr_risk:,.2f}")
k4.metric("Projected MRR Saved", f"${float(mrr_saved):,.2f}")

tab_dash, tab_play = st.tabs(["Dashboard", "LLM Retention Playbook"])

# ---------- Dashboard ----------
with tab_dash:
    left, right = st.columns(2)

    with left:
        st.subheader("Churn Rate % by Inactivity Bucket")
        if {"last_login_days", "churned"} <= set(df.columns) and total_users:
            tmp = df.copy()
            tmp["bucket"] = pd.cut(
                tmp["last_login_days"], bins=[-1, 7, 14, 30, float("inf")],
                labels=BUCKET_LABELS,
            )
            b = (tmp.groupby("bucket", observed=False)["churned"].mean() * 100).reset_index()
            b.columns = ["bucket", "churn_rate"]
            fig = px.bar(b, x="bucket", y="churn_rate", text=b["churn_rate"].round(2),
                         labels={"bucket": "Inactivity", "churn_rate": "Churn Rate %"})
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data for the current filters.")

    with right:
        st.subheader("MRR at Risk ($) by Plan and Action")
        if {"subscription_type", "recommended_action", "mrr_at_risk"} <= set(df.columns) and total_users:
            g = (df.groupby(["subscription_type", "recommended_action"], as_index=False)
                   ["mrr_at_risk"].sum())
            fig = px.bar(g, x="subscription_type", y="mrr_at_risk",
                         color="recommended_action", barmode="stack",
                         labels={"mrr_at_risk": "MRR at Risk ($)",
                                 "subscription_type": "Subscription"})
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data for the current filters.")

    st.subheader("User Action Queue")
    cols = [c for c in TABLE_COLS if c in df.columns]
    queue = df[cols]
    if "risk_score" in queue.columns:
        queue = queue.sort_values("risk_score", ascending=False)
    st.dataframe(queue, use_container_width=True, hide_index=True)
    st.download_button(
        "Download queue as CSV",
        data=queue.to_csv(index=False).encode("utf-8"),
        file_name="user_action_queue.csv",
        mime="text/csv",
    )

# ---------- Playbook ----------
with tab_play:
    if playbook_data is None:
        st.warning("outputs/retention_playbook.json not found. Run the engine first.")
    else:
        playbook = playbook_data.get("playbook", {}) or {}
        status = playbook_data.get("validation_status", "unknown")
        source = playbook_data.get("source", "unknown")
        unverified = playbook_data.get("unverified_numbers", []) or []

        b1, b2, b3 = st.columns(3)
        if str(status).lower() in {"validated", "passed", "verified", "ok"}:
            b1.success(f"Validation: {status}")
        else:
            b1.warning(f"Validation: {status}")
        b2.info(f"Source: {source}")
        if unverified:
            b3.warning(f"Unverified numbers: {len(unverified)}")
            with st.expander("Show unverified numbers"):
                st.write(unverified)
        else:
            b3.success("Unverified numbers: 0")

        st.subheader("Executive Summary")
        render(playbook.get("executive_summary", "Not available."))

        st.subheader("Top 3 Churn Drivers")
        render(playbook.get("top_3_churn_drivers", "Not available."))

        st.subheader("FFM Downgrade Strategy")
        render(playbook.get("ffm_downgrade_strategy", "Not available."))

        st.subheader("Automated Campaign Templates")
        templates = playbook.get("automated_campaign_templates", [])
        if isinstance(templates, dict):
            templates = [{"name": k, **v} if isinstance(v, dict) else {"name": k, "template": v}
                         for k, v in templates.items()]
        if not templates:
            st.write("Not available.")
        for i in range(0, len(templates), 2):
            row = st.columns(2)
            for col, tpl in zip(row, templates[i:i + 2]):
                with col, st.container(border=True):
                    render(tpl)
