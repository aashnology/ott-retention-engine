"""OTT retention engine: churn risk scoring, next-best-action and KPI export.

Pipeline
--------
1. Load and validate ``data/netflix_customer_churn.csv``.
2. Clean missing / malformed values without dropping rows unless unavoidable.
3. Compute a deterministic 0-100 churn risk score per user and map it to a tier.
4. Assign a rule-based next-best-action (NBA) to every user.
5. Aggregate KPIs and export:
   - ``outputs/scored_users.csv``
   - ``outputs/summary_metrics.json`` (compact, LLM-friendly)

Usage
-----
    python src/retention_engine.py
    python src/retention_engine.py --input data/x.csv --output-dir outputs
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOG = logging.getLogger("retention_engine")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "netflix_customer_churn.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS: list[str] = [
    "customer_id", "age", "gender", "subscription_type", "watch_hours",
    "last_login_days", "region", "device", "monthly_fee", "churned",
    "payment_method", "number_of_profiles", "avg_watch_time_per_day",
    "favorite_genre",
]
NUMERIC_COLUMNS: list[str] = [
    "age", "watch_hours", "last_login_days", "monthly_fee", "churned",
    "number_of_profiles", "avg_watch_time_per_day",
]
CATEGORICAL_COLUMNS: list[str] = [
    "gender", "subscription_type", "region", "device", "payment_method",
]
UNKNOWN = "Unknown"

# --------------------------------------------------------------------------- #
# Scoring configuration
# --------------------------------------------------------------------------- #
# Component weights; they must sum to 1.0 so the final score stays in 0-100.
WEIGHTS: dict[str, float] = {
    "inactivity": 0.40,
    "watch_hours": 0.15,
    "avg_watch_time": 0.20,
    "household_lock_in": 0.25,
}
INACTIVITY_CAP_DAYS = 60       # logins this stale are treated as maximum inactivity
MAX_PROFILES_FOR_LOCK_IN = 5   # profile counts above this add no extra lock-in

# Lower bound of each tier, evaluated from the top down.
TIER_THRESHOLDS: list[tuple[str, float]] = [
    ("Critical", 70.0),
    ("High", 55.0),
    ("Medium", 40.0),
    ("Low", 0.0),
]
AT_RISK_TIERS = {"High", "Critical"}

# --------------------------------------------------------------------------- #
# Next-best-action configuration
# --------------------------------------------------------------------------- #
ACTION_DOWNGRADE = "Tier Downgrade Offer (to Basic or FFM Ad-Supported)"
ACTION_GENRE_PUSH = "Automated Genre Re-Engagement Push"
ACTION_AUTOPAY = "Auto-Pay Incentive + 15-Day Grace Lock"
ACTION_FAMILY_SHARE = "Multi-Profile Family Share Prompt"
ACTION_MONITOR = "No Intervention (Monitor)"
ACTION_FALLBACK = "Targeted Retention Outreach"  # at-risk users matching no rule

PAID_TIERS_FOR_DOWNGRADE = {"premium", "standard"}
LOW_WATCH_QUANTILE = 0.25            # "low" avg_watch_time_per_day = bottom quartile
GENRE_PUSH_MIN_INACTIVE_DAYS = 21
MANUAL_PAYMENT_TOKENS = ("gift", "crypto", "manual", "cash", "voucher", "prepaid")
AUTO_RENEW_PAYMENT_TOKENS = ("credit", "debit", "paypal", "upi", "autopay", "auto")

# --------------------------------------------------------------------------- #
# KPI configuration
# --------------------------------------------------------------------------- #
SAVE_RATE = 0.25
INACTIVITY_BINS = [-np.inf, 7, 14, 30, np.inf]
INACTIVITY_LABELS = ["0-7d", "8-14d", "15-30d", "30d+"]
INSIGHT_DIMENSIONS = [
    "subscription_type", "region", "device", "payment_method",
    "favorite_genre", "inactivity_bucket", "number_of_profiles",
]
MIN_COHORT_SIZE = 50
TOP_N_INSIGHTS = 5


# --------------------------------------------------------------------------- #
# Loading, validation, cleaning
# --------------------------------------------------------------------------- #
def validate_schema(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if any required column is absent.

    Extra columns are tolerated and carried through to the output unchanged.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")


def load_data(path: Path) -> pd.DataFrame:
    """Read the raw CSV and validate its schema."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path)
    validate_schema(df)
    LOG.info("Loaded %d rows x %d columns from %s", *df.shape, path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of ``df``.

    Rules
    -----
    - Rows without a ``customer_id`` or a valid binary ``churned`` label are
      dropped, since neither can be imputed without distorting the KPIs.
    - Duplicate ``customer_id`` rows keep the first occurrence.
    - Numeric columns are coerced; invalid values become NaN and are filled
      with the column median. Negative values are clipped to zero.
    - Categorical columns are whitespace-stripped; blanks become ``Unknown``.
    - ``favorite_genre`` blanks are kept as NaN so the genre rule can test for
      its presence.
    """
    out = df.copy()
    n_start = len(out)

    for col in ["customer_id", *CATEGORICAL_COLUMNS, "favorite_genre"]:
        out[col] = out[col].astype("string").str.strip()
        out[col] = out[col].replace("", pd.NA)

    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["churned"] = out["churned"].where(out["churned"].isin([0, 1]))
    out = out.dropna(subset=["customer_id", "churned"])
    out = out.drop_duplicates(subset="customer_id", keep="first")

    for col in NUMERIC_COLUMNS:
        if col == "churned":
            continue
        median = out[col].median()
        out[col] = out[col].fillna(0.0 if pd.isna(median) else median).clip(lower=0)

    out["churned"] = out["churned"].astype(int)
    out["age"] = out["age"].round().astype(int)
    out["last_login_days"] = out["last_login_days"].round().astype(int)
    out["number_of_profiles"] = out["number_of_profiles"].round().clip(lower=1).astype(int)

    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].fillna(UNKNOWN).astype(str)
    out["customer_id"] = out["customer_id"].astype(str)
    out["favorite_genre"] = out["favorite_genre"].astype(object).where(
        out["favorite_genre"].notna(), np.nan
    )

    dropped = n_start - len(out)
    if dropped:
        LOG.warning("Dropped %d rows (missing id/label or duplicate id)", dropped)
    if out.empty:
        raise ValueError("No valid rows remain after cleaning.")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Risk scoring
# --------------------------------------------------------------------------- #
def _inverse_percentile(series: pd.Series) -> pd.Series:
    """Map a series to 0-100 where the lowest values score highest.

    Percentile ranks keep the score robust to the heavy right tail that
    watch-time columns typically have.
    """
    return (1.0 - series.rank(method="average", pct=True)) * 100.0


def compute_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``risk_score`` (0-100), ``risk_tier`` and ``mrr_at_risk``.

    Components, each scaled 0-100 (higher means more likely to churn):
    - inactivity: ``last_login_days`` relative to ``INACTIVITY_CAP_DAYS``
    - watch_hours: inverse percentile rank
    - avg_watch_time: inverse percentile rank of ``avg_watch_time_per_day``
    - household_lock_in: fewer profiles means weaker lock-in

    The final score is the weighted sum using ``WEIGHTS``.
    """
    out = df.copy()

    inactivity = (out["last_login_days"] / INACTIVITY_CAP_DAYS).clip(0, 1) * 100.0
    watch_hours = _inverse_percentile(out["watch_hours"])
    avg_watch = _inverse_percentile(out["avg_watch_time_per_day"])
    profiles = out["number_of_profiles"].clip(1, MAX_PROFILES_FOR_LOCK_IN)
    lock_in = (1.0 - (profiles - 1) / (MAX_PROFILES_FOR_LOCK_IN - 1)) * 100.0

    score = (
        WEIGHTS["inactivity"] * inactivity
        + WEIGHTS["watch_hours"] * watch_hours
        + WEIGHTS["avg_watch_time"] * avg_watch
        + WEIGHTS["household_lock_in"] * lock_in
    )
    out["risk_score"] = score.clip(0, 100).round(2)

    tier = pd.Series("Low", index=out.index, dtype=object)
    for name, lower in reversed(TIER_THRESHOLDS):
        tier = tier.mask(out["risk_score"] >= lower, name)
    out["risk_tier"] = tier

    out["mrr_at_risk"] = np.where(
        out["risk_tier"].isin(AT_RISK_TIERS), out["monthly_fee"], 0.0
    ).round(2)
    return out


# --------------------------------------------------------------------------- #
# Next-best-action engine
# --------------------------------------------------------------------------- #
def _is_manual_payment(payment: pd.Series) -> pd.Series:
    """Flag manual / high-friction payment methods (gift card, crypto, etc.).

    Methods that match a known auto-renew token are never flagged, even if
    they also contain a manual token.
    """
    p = payment.str.lower()
    manual = p.str.contains("|".join(MANUAL_PAYMENT_TOKENS), regex=True)
    auto = p.str.contains("|".join(AUTO_RENEW_PAYMENT_TOKENS), regex=True)
    return manual & ~auto


def assign_actions(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``recommended_action`` using ordered, first-match-wins rules.

    Priority (highest first):
    1. Low risk                                      -> monitor only
    2. High/Critical + Premium/Standard + low watch  -> tier downgrade offer
    3. Medium/High + manual payment method           -> auto-pay incentive
    4. Inactive >= 21 days + favorite genre known    -> genre re-engagement push
    5. Single profile + Standard/Premium             -> family share prompt
    6. Anything else that is Medium or above         -> targeted outreach

    "Low" avg watch time is the bottom ``LOW_WATCH_QUANTILE`` of the cleaned
    population, so the threshold adapts to the data instead of being hard-coded.
    """
    out = df.copy()
    sub = out["subscription_type"].str.lower()
    tier = out["risk_tier"]

    low_watch_cut = out["avg_watch_time_per_day"].quantile(LOW_WATCH_QUANTILE)
    LOG.info("Low avg_watch_time_per_day cutoff: %.3f", low_watch_cut)

    conditions = [
        tier.eq("Low"),
        tier.isin(AT_RISK_TIERS)
        & sub.isin(PAID_TIERS_FOR_DOWNGRADE)
        & out["avg_watch_time_per_day"].le(low_watch_cut),
        tier.isin({"Medium", "High"}) & _is_manual_payment(out["payment_method"]),
        out["last_login_days"].ge(GENRE_PUSH_MIN_INACTIVE_DAYS)
        & out["favorite_genre"].notna(),
        out["number_of_profiles"].eq(1) & sub.isin(PAID_TIERS_FOR_DOWNGRADE),
    ]
    choices = [
        ACTION_MONITOR, ACTION_DOWNGRADE, ACTION_AUTOPAY,
        ACTION_GENRE_PUSH, ACTION_FAMILY_SHARE,
    ]
    out["recommended_action"] = np.select(conditions, choices, default=ACTION_FALLBACK)
    return out


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
def add_inactivity_bucket(df: pd.DataFrame) -> pd.Series:
    """Return the inactivity bucket label for each row (not stored in output)."""
    return pd.cut(
        df["last_login_days"], bins=INACTIVITY_BINS,
        labels=INACTIVITY_LABELS, right=True,
    ).astype(str)


def churn_by(df: pd.DataFrame, by: pd.Series | str) -> list[dict[str, Any]]:
    """Churn rate per group as a list of compact dicts, sorted by rate."""
    g = df.groupby(by, observed=True)["churned"].agg(users="size", churned="sum")
    g["churn_rate_pct"] = (g["churned"] / g["users"] * 100).round(2)
    g = g.sort_values("churn_rate_pct", ascending=False).reset_index()
    first = g.columns[0]
    return [
        {
            "group": str(r[first]),
            "users": int(r["users"]),
            "churned": int(r["churned"]),
            "churn_rate_pct": float(r["churn_rate_pct"]),
        }
        for _, r in g.iterrows()
    ]


def top_cohort_insights(df: pd.DataFrame, overall_rate: float) -> list[dict[str, Any]]:
    """Rank cohorts by excess churners versus the overall churn rate.

    Excess churners = churned - overall_rate * cohort_size. Ranking on this
    favours cohorts that are both over-indexed and large enough to matter,
    rather than tiny cohorts with extreme rates. Cohorts smaller than
    ``MIN_COHORT_SIZE`` are ignored.
    """
    rows: list[dict[str, Any]] = []
    for dim in INSIGHT_DIMENSIONS:
        g = df.groupby(dim, observed=True).agg(
            users=("churned", "size"),
            churned=("churned", "sum"),
            mrr_at_risk=("mrr_at_risk", "sum"),
            avg_risk_score=("risk_score", "mean"),
        )
        g = g[g["users"] >= MIN_COHORT_SIZE]
        for value, r in g.iterrows():
            rate = r["churned"] / r["users"]
            rows.append({
                "cohort": f"{dim}={value}",
                "users": int(r["users"]),
                "churn_rate_pct": round(rate * 100, 2),
                "lift_vs_overall": round(rate / overall_rate, 3) if overall_rate else None,
                "excess_churners": round(r["churned"] - overall_rate * r["users"], 1),
                "mrr_at_risk": round(float(r["mrr_at_risk"]), 2),
                "avg_risk_score": round(float(r["avg_risk_score"]), 2),
            })
    rows.sort(key=lambda x: x["excess_churners"], reverse=True)
    return rows[:TOP_N_INSIGHTS]


def build_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate all KPIs into a JSON-serialisable dict."""
    work = df.assign(inactivity_bucket=add_inactivity_bucket(df))
    overall_rate = float(work["churned"].mean())

    at_risk = work["risk_tier"].isin(AT_RISK_TIERS)
    mrr_at_risk = float(work.loc[at_risk, "monthly_fee"].sum())
    intervened = at_risk & work["recommended_action"].ne(ACTION_MONITOR)
    mrr_saved = SAVE_RATE * float(work.loc[intervened, "monthly_fee"].sum())

    tier_order = [name for name, _ in TIER_THRESHOLDS]
    tier_counts = work["risk_tier"].value_counts().reindex(tier_order, fill_value=0)
    action_counts = work["recommended_action"].value_counts()

    bucket_stats = churn_by(work, "inactivity_bucket")
    bucket_stats.sort(key=lambda x: INACTIVITY_LABELS.index(x["group"]))

    return {
        "overview": {
            "total_users": int(len(work)),
            "churned_users": int(work["churned"].sum()),
            "overall_churn_rate_pct": round(overall_rate * 100, 2),
            "total_mrr": round(float(work["monthly_fee"].sum()), 2),
            "mrr_at_risk": round(mrr_at_risk, 2),
            "mrr_at_risk_pct": round(
                mrr_at_risk / float(work["monthly_fee"].sum()) * 100, 2
            ),
            "projected_mrr_saved": round(mrr_saved, 2),
            "save_rate_assumption": SAVE_RATE,
            "avg_risk_score": round(float(work["risk_score"].mean()), 2),
        },
        "risk_tier_counts": {k: int(v) for k, v in tier_counts.items()},
        "recommended_action_counts": {k: int(v) for k, v in action_counts.items()},
        "churn_by_subscription_type": churn_by(work, "subscription_type"),
        "churn_by_region": churn_by(work, "region"),
        "churn_by_device": churn_by(work, "device"),
        "churn_by_inactivity_bucket": bucket_stats,
        "top_cohort_insights": top_cohort_insights(work, overall_rate),
    }


def render_json(obj: Any, depth: int = 0, max_expand: int = 2) -> str:
    """Serialise ``obj`` to JSON, expanding only the top ``max_expand`` levels.

    Deeper structures (e.g. one dict per cohort) are written on a single line.
    This keeps the file short enough to ingest cheaply while staying readable.
    """
    if depth >= max_expand or not isinstance(obj, (dict, list)):
        return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))
    pad, inner = "  " * depth, "  " * (depth + 1)
    if isinstance(obj, dict):
        items = [
            f"{inner}{json.dumps(k)}: {render_json(v, depth + 1, max_expand)}"
            for k, v in obj.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    items = [f"{inner}{render_json(v, depth + 1, max_expand)}" for v in obj]
    return "[\n" + ",\n".join(items) + f"\n{pad}]"


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export_outputs(df: pd.DataFrame, summary: dict[str, Any], output_dir: Path) -> None:
    """Write ``scored_users.csv`` and ``summary_metrics.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)

    scored_cols = REQUIRED_COLUMNS + [
        "risk_score", "risk_tier", "recommended_action", "mrr_at_risk",
    ]
    extras = [c for c in df.columns if c not in scored_cols]
    scored_path = output_dir / "scored_users.csv"
    df[scored_cols + extras].to_csv(scored_path, index=False)

    summary_path = output_dir / "summary_metrics.json"
    text = render_json(summary)
    summary_path.write_text(text + "\n", encoding="utf-8")

    n_lines = text.count("\n") + 1
    if n_lines > 150:
        LOG.warning("summary_metrics.json has %d lines (target <= 150)", n_lines)
    LOG.info("Wrote %s and %s (%d lines)", scored_path, summary_path, n_lines)


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #
def run(input_path: Path, output_dir: Path) -> dict[str, Any]:
    """Execute the full pipeline and return the summary dict."""
    raw = load_data(input_path)
    clean = clean_data(raw)
    scored = assign_actions(compute_risk_scores(clean))
    summary = build_summary(scored)
    export_outputs(scored, summary, output_dir)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OTT retention & NBA engine")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint. Returns a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args(argv)
    try:
        summary = run(args.input, args.output_dir)
    except (FileNotFoundError, ValueError) as exc:
        LOG.error("%s", exc)
        return 1
    ov = summary["overview"]
    LOG.info(
        "Churn %.2f%% | MRR at risk %.2f | Projected MRR saved %.2f",
        ov["overall_churn_rate_pct"], ov["mrr_at_risk"], ov["projected_mrr_saved"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
