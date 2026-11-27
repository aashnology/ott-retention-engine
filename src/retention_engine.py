"""Deterministic churn scoring and next-best-action engine.

Reads the raw subscriber file, scores every user 0-100 on churn risk, assigns one
retention action per at-risk user (first matching rule wins) and writes:

  outputs/scored_users.csv      per-user scores and actions (dashboard table)
  outputs/summary_metrics.json  compact aggregate used as the only LLM input
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = ["age", "watch_hours", "last_login_days", "monthly_fee", "churned",
           "number_of_profiles", "avg_watch_time_per_day"]
TEXT = ["customer_id", "gender", "subscription_type", "region", "device",
        "payment_method", "favorite_genre"]

WEIGHTS = {"inactivity": 0.40, "watch_hours": 0.15, "daily_watch": 0.20, "lock_in": 0.25}
INACTIVITY_CAP_DAYS = 60
TIERS = [(70, "Critical"), (55, "High"), (40, "Medium"), (0, "Low")]
AT_RISK_THRESHOLD = 55
SAVE_RATE = 0.25
MAX_EXPAND = 2

NO_ACTION = "No Intervention (Monitor)"
ACT_PAYMENT = "Auto-Pay Incentive + 15-Day Grace Lock"
ACT_DOWNGRADE = "Tier Downgrade Offer (to Basic or FFM Ad-Supported)"
ACT_GENRE = "Automated Genre Re-Engagement Push"
ACT_FAMILY = "Multi-Profile Family Share Prompt"
ACT_FALLBACK = "Targeted Retention Outreach"
FRICTION_PAYMENTS = {"Crypto", "Gift Card"}
BUCKETS = [("0-7d", 0, 7), ("8-14d", 8, 14), ("15-30d", 15, 30), ("30d+", 31, 10**6)]


def load_and_clean(path):
    df = pd.read_csv(path)
    for col in TEXT:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    df = df.drop_duplicates(subset="customer_id", keep="first").copy()
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median()).clip(lower=0)
    df["churned"] = df["churned"].round().astype(int)
    for col in ["age", "last_login_days", "number_of_profiles"]:
        df[col] = df[col].round().astype(int)
    return df.reset_index(drop=True)


def score(df):
    inactivity = df["last_login_days"].clip(upper=INACTIVITY_CAP_DAYS) / INACTIVITY_CAP_DAYS * 100
    # Percentile ranks keep a handful of extreme binge-watchers from flattening everyone else
    low_hours = (1 - df["watch_hours"].rank(pct=True)) * 100
    low_daily = (1 - df["avg_watch_time_per_day"].rank(pct=True)) * 100
    p = df["number_of_profiles"]
    lock_in = (p.max() - p) / (p.max() - p.min()) * 100
    df["risk_score"] = (WEIGHTS["inactivity"] * inactivity + WEIGHTS["watch_hours"] * low_hours
                        + WEIGHTS["daily_watch"] * low_daily + WEIGHTS["lock_in"] * lock_in)
    df["risk_tier"] = "Low"
    for floor, name in reversed(TIERS):
        df.loc[df["risk_score"] >= floor, "risk_tier"] = name
    df["at_risk"] = df["risk_score"] >= AT_RISK_THRESHOLD
    df["mrr_at_risk"] = np.where(df["at_risk"], df["monthly_fee"], 0.0)
    return df


def assign_actions(df):
    q25 = df["avg_watch_time_per_day"].quantile(0.25)
    rules = [
        (ACT_PAYMENT, df["payment_method"].isin(FRICTION_PAYMENTS)),
        (ACT_DOWNGRADE, (df["avg_watch_time_per_day"] <= q25)
         & df["subscription_type"].isin(["Standard", "Premium"])),
        (ACT_GENRE, (df["last_login_days"] >= 21) & df["favorite_genre"].notna()),
        (ACT_FAMILY, (df["number_of_profiles"] == 1) & (df["monthly_fee"] > 0)),
        (ACT_FALLBACK, pd.Series(True, index=df.index)),
    ]
    action = pd.Series(NO_ACTION, index=df.index, dtype="object")
    open_rows = df["at_risk"].copy()
    eligible = {}
    for name, mask in rules:
        eligible[name] = int((mask & df["at_risk"]).sum())
        hit = open_rows & mask
        action[hit] = name
        open_rows &= ~hit
    df["recommended_action"] = action
    return df, q25, eligible


def _segment(df, mask, base):
    sub = df[mask]
    rate = sub["churned"].mean() * 100
    return {"users": int(len(sub)), "churn_pct": round(rate, 2),
            "lift": round(rate / base, 2),
            "excess_churners": round(len(sub) * (rate - base) / 100, 1),
            "mrr_at_risk": round(float(sub["mrr_at_risk"].sum()), 2)}


def build_summary(df, q25, eligible):
    base = df["churned"].mean() * 100
    total_mrr = df["monthly_fee"].sum()
    risk_mrr = df["mrr_at_risk"].sum()
    summary = {
        "meta": {
            "users": int(len(df)), "churned_users": int(df["churned"].sum()),
            "churn_pct": round(base, 2), "total_mrr": round(float(total_mrr), 2),
            "mrr_at_risk": round(float(risk_mrr), 2),
            "mrr_at_risk_pct": round(risk_mrr / total_mrr * 100, 2),
            "at_risk_users": int(df["at_risk"].sum()), "save_rate_assumption": SAVE_RATE,
            "projected_mrr_saved": round(float(risk_mrr * SAVE_RATE), 2),
        },
        "tiers": {t: int((df["risk_tier"] == t).sum()) for _, t in TIERS},
        "inactivity": [{"bucket": b, **_segment(df, df["last_login_days"].between(lo, hi), base)}
                       for b, lo, hi in BUCKETS],
        "top_segments": {},
    }
    for dim in ["subscription_type", "payment_method", "region", "device", "favorite_genre"]:
        segs = [{"value": str(v), **_segment(df, df[dim] == v, base)} for v in df[dim].dropna().unique()]
        segs.sort(key=lambda s: s["lift"], reverse=True)
        summary["top_segments"][dim] = segs[:MAX_EXPAND]
    acts = df[df["at_risk"]].groupby("recommended_action").agg(
        users=("customer_id", "size"), mrr_at_risk=("mrr_at_risk", "sum"))
    summary["actions"] = [{"action": a, "users": int(r.users), "mrr_at_risk": round(float(r.mrr_at_risk), 2)}
                          for a, r in acts.sort_values("users", ascending=False).iterrows()]
    summary["rule_matches_before_precedence"] = {k: v for k, v in eligible.items()}
    summary["thresholds"] = {"daily_watch_q25_hours": round(float(q25), 3),
                             "at_risk_score": AT_RISK_THRESHOLD, "inactivity_cap_days": INACTIVITY_CAP_DAYS}
    return summary


def dump_compact(summary):
    """One line per record so the file stays short and cheap to feed an LLM."""
    out = ["{"]
    keys = list(summary)
    for i, key in enumerate(keys):
        val, comma = summary[key], "," if i < len(keys) - 1 else ""
        one = lambda o: json.dumps(o, allow_nan=False, separators=(", ", ": "))
        if isinstance(val, list):
            out.append(f'  "{key}": [')
            out += [f"    {one(item)}{',' if j < len(val) - 1 else ''}" for j, item in enumerate(val)]
            out.append(f"  ]{comma}")
        elif key == "top_segments":
            out.append(f'  "{key}": {{')
            dims = list(val)
            for j, dim in enumerate(dims):
                out.append(f'    "{dim}": {one(val[dim])}{"," if j < len(dims) - 1 else ""}')
            out.append(f"  }}{comma}")
        elif key in ("meta", "rule_matches_before_precedence", "thresholds", "tiers"):
            out.append(f'  "{key}": {one(val)}{comma}')
    out.append("}")
    return "\n".join(out) + "\n"


def run(data_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_clean(data_path)
    df = score(df)
    df, q25, eligible = assign_actions(df)
    summary = build_summary(df, q25, eligible)
    text = dump_compact(summary)
    json.loads(text)  # fail loudly on invalid JSON (e.g. NaN) before anything is written
    (out_dir / "summary_metrics.json").write_text(text, encoding="utf-8")
    cols = ["customer_id", "age", "gender", "subscription_type", "region", "device", "payment_method",
            "monthly_fee", "watch_hours", "last_login_days", "avg_watch_time_per_day",
            "number_of_profiles", "favorite_genre", "churned", "risk_score", "risk_tier",
            "recommended_action", "mrr_at_risk"]
    df["risk_score"] = df["risk_score"].round(2)
    df[cols].to_csv(out_dir / "scored_users.csv", index=False)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/netflix_customer_churn.csv")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    s = run(args.data, args.out)
    print(f"Scored {s['meta']['users']} users | at risk: {s['meta']['at_risk_users']} | "
          f"MRR at risk: ${s['meta']['mrr_at_risk']:,.2f}")
