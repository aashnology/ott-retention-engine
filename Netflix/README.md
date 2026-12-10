# ott-retention-engine

A hybrid churn-retention system for an OTT streaming service. Deterministic Python scoring identifies who is likely to leave and how much revenue is exposed; a guardrailed, open-source LLM layer turns those verified numbers into an actionable retention playbook. A Streamlit dashboard and a Power BI-ready export sit on top.

## Problem Statement

Subscription streaming businesses lose revenue quietly: a user stops logging in, then cancels. Blanket discounts burn margin, and generic win-back emails ignore why each segment leaves.

This project answers three questions on a 5,000-user customer dataset:

1. Who is at risk, and how severe is it?
2. How much monthly recurring revenue (MRR) is exposed?
3. Which intervention should each user receive?

## Hybrid Architecture

```
data (CSV) â”€â”€â–º Deterministic scoring (pandas) â”€â”€â–º outputs/scored_users.csv
                        â”‚                        outputs/summary_metrics.json
                        â–¼
          Ollama LLM + Pydantic schema â”€â”€â–º numeric cross-check â”€â”€â–º outputs/retention_playbook.json
                                                                         â”‚
                                          Streamlit dashboard (app.py) â—„â”€â”˜
                                          Power BI (scored_users.csv)
```

**Layer 1: Deterministic Python scoring (`src/retention_engine.py`)**
All numbers (risk scores, risk tiers, MRR at risk, projected MRR saved, recommended actions) are computed in plain Python. They are reproducible and auditable. The LLM never calculates anything.

**Layer 2: Guardrailed open-source LLM layer (Ollama + Pydantic)**
- A local open-source model (via Ollama) receives only a compact summary of the computed metrics, not raw rows. This avoids token bloat and keeps data on the machine.
- Output is forced into a Pydantic schema (`executive_summary`, `top_3_churn_drivers`, `ffm_downgrade_strategy`, `automated_campaign_templates`). Malformed output fails validation and is retried or rejected.
- **Numeric cross-checking:** every number in the generated text is extracted and compared against the deterministic metrics. Numbers that cannot be matched are listed in `unverified_numbers` and `validation_status` reflects the result. This is the hallucination guard.

The dashboard surfaces `validation_status`, `source`, and `unverified_numbers` as badges so a reader always knows how far to trust the playbook.

## Key Findings

| Metric | Value |
|---|---|
| Overall churn rate | **50.3%** |
| MRR at risk | **$27,907.47** |
| Churn at `30d+` inactivity | **75.09%** |
| Basic tier churn | **61.83%** |
| Churn among Crypto payers (payment friction) | **59.7%** |

Takeaways: inactivity is the strongest signal, the Basic tier is the most fragile, and Crypto payment friction is a measurable churn driver worth a dedicated fix.

## Repository Structure

```
ott-retention-engine/
â”œâ”€â”€ app.py                      # Streamlit dashboard
â”œâ”€â”€ src/
â”‚   â””â”€â”€ retention_engine.py     # Scoring + LLM playbook pipeline
â”œâ”€â”€ outputs/
â”‚   â”œâ”€â”€ scored_users.csv        # Per-user scores and recommended actions
â”‚   â”œâ”€â”€ summary_metrics.json    # Aggregate KPIs
â”‚   â””â”€â”€ retention_playbook.json # Validated LLM playbook
â”œâ”€â”€ requirements.txt
â””â”€â”€ README.md
```

## Setup & Run

**Prerequisites:** Python 3.10+ and [Ollama](https://ollama.com) installed.

```bash
git clone https://github.com/aashnology/ott-retention-engine.git
cd ott-retention-engine

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas streamlit plotly pydantic ollama
```

Pull the open-source model used by the engine and make sure the Ollama server is running:

```bash
ollama pull llama3.2         # the model configured in src/retention_engine.py
ollama serve
```

Run the pipeline, then launch the dashboard:

```bash
python src/retention_engine.py
streamlit run app.py
```

The dashboard also has a **Re-run retention engine** button in the sidebar that executes `src/retention_engine.py` live and refreshes the data.

### Dashboard contents

- KPI row: Total Users, Churn Rate %, MRR at Risk ($), Projected MRR Saved ($)
- Sidebar filters: `subscription_type`, `region`, `risk_tier`, `recommended_action`
- Churn Rate % by inactivity bucket (`0-7d`, `8-14d`, `15-30d`, `30d+`)
- MRR at Risk by subscription type and recommended action
- Filterable user action queue with CSV download
- Validated LLM Retention Playbook tab

## Power BI Integration

`outputs/scored_users.csv` is a flat, one-row-per-user table and can be used directly as a Power BI data source.

1. **Get Data â†’ Text/CSV** and select `outputs/scored_users.csv`.
2. In Power Query, confirm types: `last_login_days` (whole number), `risk_score` and `mrr_at_risk` (decimal), `customer_id` (text).
3. Suggested measures (DAX):

```
Total Users = DISTINCTCOUNT(scored_users[customer_id])
Churn Rate % = AVERAGE(scored_users[churned]) * 100
MRR at Risk = SUM(scored_users[mrr_at_risk])
```

4. Add a calculated column for inactivity buckets to mirror the dashboard:

```
Inactivity Bucket =
SWITCH(
    TRUE(),
    scored_users[last_login_days] <= 7, "0-7d",
    scored_users[last_login_days] <= 14, "8-14d",
    scored_users[last_login_days] <= 30, "15-30d",
    "30d+"
)
```

5. Use `subscription_type`, `region`, `risk_tier`, and `recommended_action` as slicers. After re-running the engine, click **Refresh** in Power BI to pick up the new file.

## Tech Stack

Python, pandas, Streamlit, Plotly, Pydantic, Ollama (open-source LLMs), Power BI.
