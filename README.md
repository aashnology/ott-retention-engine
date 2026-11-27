# OTT Retention Engine

**Live dashboard: https://aashnology.github.io/ott-retention-engine/**

A deterministic churn-scoring and next-best-action pipeline for an OTT subscription service, with a token-minimal, guardrailed LLM layer and a static dashboard (KPIs, charts, filters, action queue, playbook tab).

## 1. What Is the Dataset

**Kaggle Dataset Used: [Netflix Customer Churn & Engagement Analytics]([url](https://www.kaggle.com/datasets/zeyadmohamed26/netflix-customer-churn-and-engagement-analytics))**

`data/netflix_customer_churn.csv` holds **5,000 subscriber records across 14 attributes**:

| Group | Columns |
|---|---|
| Demographics | `age`, `gender`, `region` |
| Subscription & billing | `subscription_type`, `monthly_fee`, `payment_method` |
| Engagement & household lock-in | `watch_hours`, `last_login_days`, `avg_watch_time_per_day`, `number_of_profiles`, `favorite_genre`, `device` |
| Target | `churned` (binary) |

## 2. How It Was Done (Methodology & Deterministic Pipeline)

**Schema validation & cleaning (`src/retention_engine.py`).** Numeric fields are coerced with median imputation, negative values are clipped to zero, missing `favorite_genre` values are kept as missing so the rules can see them, and `customer_id` is deduplicated.

**Composite churn risk score (0-100).**

| Component | Weight |
|---|---|
| Inactivity (`last_login_days`, capped at 60 days) | 40% |
| Inverse percentile rank of `avg_watch_time_per_day` | 20% |
| Inverse percentile rank of total `watch_hours` | 15% |
| Household lock-in (fewer `number_of_profiles` = higher risk) | 25% |

Percentile ranks are used for watch time because binge behavior is heavily right-skewed. Tiers: **Critical** (70+), **High** (55-69), **Medium** (40-54), **Low** (<40). Users scoring 55+ are treated as at risk, and **MRR at risk** is the monthly fee of those users.

**First-match-wins next-best-action engine.** Each at-risk user gets exactly one action, evaluated in this order:

1. `Auto-Pay Incentive + 15-Day Grace Lock` for involuntary payment friction (Crypto, Gift Card).
2. `Tier Downgrade Offer (to Basic or FFM Ad-Supported)` for Standard/Premium users in the bottom quartile of daily watch time (`quantile(0.25)`).
3. `Automated Genre Re-Engagement Push` at 21+ inactive days (requires a known favorite genre).
4. `Multi-Profile Family Share Prompt` for single-profile paid users.
5. `Targeted Retention Outreach` as the fallback, so no at-risk subscriber goes unaddressed.

Because of first-match precedence, 703 at-risk users *match* the downgrade rule, but **395** are routed to it after payment-friction users are handled first.

## 3. How AI Was Used (Token-Minimal, Guardrailed Open-Source LLM Layer)

- **Zero-row ingestion.** The LLM never sees subscriber rows. `retention_engine.py` compresses the dataset into `outputs/summary_metrics.json` (26 lines, about 3 KB, versus about 546 KB of raw CSV, a >99% reduction). Only the top two segments per dimension are expanded (`MAX_EXPAND = 2`).
- **Local open-source inference with deterministic fallback (`src/llm_playbook.py`).** Calls a local Ollama model (`llama3.2`, then `mistral`) at `temperature=0.1` with schema-enforced output (`format=ExecutivePlaybook.model_json_schema()`). If Ollama is offline, it falls back to a deterministic template built from the same summary.
- **Pydantic and numeric guardrails.** Output is validated with Pydantic v2. A regex, scale-aware checker (`find_unverified_numbers`) traces every cited number back to `summary_metrics.json`; unverified figures are flagged in the output, and with `--strict` the run reverts to the template.

> The playbook committed in `outputs/` was produced by the deterministic fallback (`"source": "deterministic_fallback"`), since it was generated without a local Ollama server. Re-run `src/llm_playbook.py` with Ollama running to produce an LLM-written version.

## 4. Key Conclusions & Business Impact

- **Baseline:** 50.3% churn (2,515 of 5,000 subscribers) with **$27,907.47 MRR at risk** (40.79% of $68,417.00 total MRR).
- **30-day inactivity cliff:** users inactive more than 30 days (2,469) churn at **75.09%** (1.49x lift, 612.1 excess churners, $23,291.81 MRR at risk).
- **Tier and billing friction:** Basic churns at **61.83%** (1.23x lift); Crypto payers churn at **59.7%** (1.19x lift, $6,014.69 MRR at risk). This supports auto-pay incentives and ad-supported downgrade paths (395 users routed to downgrade, 703 match the rule).
- **Projected revenue saved:** at an assumed 25% intervention save rate, targeted actions protect **$6,976.87 in monthly recurring revenue**. The 25% is an assumption, not an observed result.

## 5. Tech Stack

- **Data & scoring engine:** Python 3.11+, Pandas, NumPy
- **Open-source AI & validation:** Ollama (`llama3.2` / `mistral`), Pydantic v2, Requests, regex numeric verifier
- **Frontend & deployment:** HTML5, Tailwind CSS, Chart.js, PapaParse, GitHub Pages (Claude did it)

### Quickstart

```bash
pip install -r requirements.txt
python src/retention_engine.py            # writes outputs/summary_metrics.json and outputs/scored_users.csv
python src/llm_playbook.py --strict       # writes outputs/retention_playbook.json (uses Ollama if running)
python -m http.server 8000                # open http://localhost:8000
```

The dashboard is static and reads `./outputs/*`, so GitHub Pages (branch `main`, folder `/`) serves it as-is.
