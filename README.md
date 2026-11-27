# OTT Retention Engine

Churn and retention analytics dashboard for an OTT subscription service.

**Live dashboard:** https://aashnology.github.io/ott-retention-engine/

The dashboard reads `outputs/summary_metrics.json`, `outputs/retention_playbook.json` and `outputs/scored_users.csv` from this repository, so those files need to be present in `outputs/` for the page to load data.

## Contents

- `index.html` - static dashboard (Tailwind, Chart.js, PapaParse via CDN)
- `data/netflix_customer_churn.csv` - source dataset
- `outputs/` - model outputs consumed by the dashboard

## Local preview

```
python -m http.server 8000
```

Then open http://localhost:8000. Opening the file directly will not work because the page uses `fetch()`.
