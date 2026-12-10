# OTT Retention & YouTube Trending Analysis

**Live OTT Dashboard:** [https://aashnology.github.io/ott-retention-engine/](https://aashnology.github.io/ott-retention-engine/)

This repository documents two analytical workstreams side by side:
1. **OTT Retention Engine (`data/netflix_customer_churn.csv` + `src/` + `index.html`):** A deterministic churn-scoring and next-best-action pipeline for an OTT subscription service, paired with a token-minimal, guardrailed local LLM layer and a static web dashboard.
2. **YouTube Trending & FilterCopy Audit (`IN_youtube_trending_data.csv` + local scripts):** An exploratory audit, deduplication, and era-aware benchmark of the India YouTube trending dataset and FilterCopy's trending catalog.

---

## Part 1: OTT Retention Engine (Netflix Customer Churn)

### 1.1 Dataset Overview
Uses `data/netflix_customer_churn.csv` (**5,000 subscriber records** across **14 attributes**):

| Group | Columns |
| --- | --- |
| Demographics | `age`, `gender`, `region` |
| Subscription & billing | `subscription_type`, `monthly_fee`, `payment_method` |
| Engagement & household lock-in | `watch_hours`, `last_login_days`, `avg_watch_time_per_day`, `number_of_profiles`, `favorite_genre`, `device` |
| Target | `churned` (binary) |

### 1.2 Methodology & Deterministic Pipeline
* **Schema validation & cleaning (`src/retention_engine.py`):** Coerces numeric fields with median imputation, clips negative values to zero, preserves missing `favorite_genre` values so downstream rules can see them, and deduplicates by `customer_id`.
* **Composite churn risk score (0–100):** Uses percentile ranks for watch-time components because binge behavior is right-skewed:
  * Inactivity (`last_login_days`, capped at 60 days): **40%**
  * Household lock-in (fewer `number_of_profiles` = higher risk): **25%**
  * Inverse percentile rank of `avg_watch_time_per_day`: **20%**
  * Inverse percentile rank of total `watch_hours`: **15%**
  * Risk tiers: **Critical** (`70+`), **High** (`55–69`), **Medium** (`40–54`), and **Low** (`<40`). Users scoring `55+` are treated as at risk, and **MRR at risk** is the sum of `monthly_fee` across those at-risk users.
* **First-match-wins next-best-action engine:** Evaluates each at-risk user in strict priority order so every at-risk subscriber gets one action:
  1. **Auto-Pay Incentive + 15-Day Grace Lock** for involuntary payment friction (`Crypto`, `Gift Card`).
  2. **Tier Downgrade Offer** (to `Basic` or ad-supported plans) for `Standard` or `Premium` users in the bottom quartile (`quantile(0.25)`) of daily watch time.
  3. **Automated Genre Re-Engagement Push** at `21+` inactive days when `favorite_genre` is known.
  4. **Multi-Profile Family Share Prompt** for single-profile paid users.
  5. **Targeted Retention Outreach** as the fallback action.
  * Because of first-match precedence, **703** at-risk users match the downgrade rule, while **395** are routed to it after payment-friction users are handled first.

### 1.3 Key Conclusions & Business Impact
* **Baseline:** **50.3%** churn (**2,515** of **5,000** subscribers) with **$27,907.47 MRR at risk** (**40.79%** of **$68,417.00** total MRR).
* **30-day inactivity cliff:** Users inactive more than 30 days (**2,469**) churn at **75.09%** (**1.49x** lift, **612.1** excess churners, **$23,291.81** MRR at risk).
* **Tier and billing friction:** `Basic` churns at **61.83%** (**1.23x** lift); `Crypto` payers churn at **59.7%** (**1.19x** lift, **$6,014.69** MRR at risk), supporting auto-pay incentives and ad-supported downgrade paths (**395** routed to downgrade, **703** match the rule).
* **Projected revenue saved:** At an assumed **25%** intervention save rate (an illustrative assumption rather than an observed result), targeted actions protect **$6,976.87** in monthly recurring revenue.

### 1.4 Guardrailed AI Layer (`src/llm_playbook.py`)
* **Zero-row ingestion:** Raw subscriber rows are never sent to an LLM. `retention_engine.py` compresses the dataset into `outputs/summary_metrics.json` (26 lines, ~3 KB vs. ~546 KB raw CSV—a >99% reduction), expanding at most the top two segments per dimension (`MAX_EXPAND = 2`).
* **Local inference with deterministic fallback:** Queries a local Ollama model (`llama3.2`, then `mistral`) at `temperature=0.1` against `ExecutivePlaybook.model_json_schema()`, falling back to a deterministic template if Ollama is offline.
* **Schema & numeric verification:** Validates output with **Pydantic v2** and checks cited numbers against `summary_metrics.json` via a scale-aware regex check (`find_unverified_numbers`), reverting to the template under `--strict` if unverified figures appear.
* **Current artifact note:** The committed `outputs/retention_playbook.json` was generated via `"source": "deterministic_fallback"` because no local Ollama server was active when it was built.

---

## Part 2: India YouTube Trending & FilterCopy Audit

### 2.1 Dataset & Hygiene Findings (`IN_youtube_trending_data.csv`)
* **Scale & deduplication:** **252,265** video-day rows across **79,413** unique `video_id`s and **5,131** unique `channelTitle`s (`~3.18` rows per video). Analyzing raw rows instead of unique videos distorts duration and lag relationships (for example, row-level lag correlation was `+0.34`, vs. `0.03` at first trending appearance and `-0.07` at peak views per video).
* **Coverage & late rows:** **46** active months total—continuous from `2020-08` through `2024-04` (`2,392` rows / `958` unique videos in `2024-04`), followed by a **31-month gap** (`May 2024` to `Nov 2026`) and a 5-day slice in early Dec 2026 (`988` rows / `566` unique videos across `2026-12-05` to `2026-12-09`, after YouTube retired its traditional public Trending page on July 21, 2025). Excluding those `988` late rows leaves **78,847** unique videos in the `Aug 2020 – Apr 2024` core window.
* **ID & field checks:** Raw CSV audit found **0** corrupted or missing `video_id`s (`#NAME?` appeared in a spreadsheet view of the labeling CSV and was reconciled by title so all **66** FilterCopy videos are accounted for). Other data caveats: **10,639** negative lag rows all fall between `-12.64h` and `0` (`0` below `-24h`), zero-dislike rows jump from **0.68%** pre-Dec 2021 to **98.52%** post-Dec 2021, and **1,699** rows have comments disabled while **2,321** have ratings disabled.

### 2.2 Key Patterns, Era Shifts & Limits
* **Video-level associations (trending videos only):** Channel presence vs. views at first trending appearance shows Spearman `ρ = 0.45`; trending days vs. peak views shows `ρ = 0.31` (vs. `0.07` at first trending appearance, since longer runs give more time to accumulate views). Within channels with `>= 10` unique videos, centered correlations with peak views are near zero for title length (`0.03`), caps ratio (`0.00`), and tag count (`0.04`). Unique-video category shares are concentrated in **Entertainment** (`43%`), **People & Blogs** (`16%`), and **Music** (`10%`).
* **Era shift in `comments_per_view`:** Platform-wide median `comments_per_view` fell from **0.182%** pre-Dec 2021 to **0.092%** Dec 2021 onward. Across channels with `0%` comments disabled:
  * **FilterCopy:** `0.129%` (`n=27`) pre-Dec 2021 → `0.052%` (`n=39`) Dec 2021 onward.
  * **The Viral Fever:** `0.280%` (`n=24`) pre-Dec 2021 → `0.195%` (`n=65`) Dec 2021 onward.
  * **The Screen Patti:** `0.254%` (`n=25`) pre-Dec 2021 → `0.211%` (`n=49`) Dec 2021 onward.
  * **Dice Media:** `0.143%` (`n=32`) pre-Dec 2021 (`n=9` Dec 2021 onward is too small to treat as a stable comparison).
* **FilterCopy title format check (66 hand-labeled videos):** Pooled medians are `0.103%` for listicles (`n=6`), `0.087%` for standalone sketches (`n=53`), and `0.070%` for series/multi-part (`n=7`), while Dec 2021 onward sits around `0.052%` across all three buckets and pre-Dec 2021 cells are very small (`n=3`, `n=23`, `n=1`).
* **What this public file cannot answer:** Why a video trends, actual watch time/retention curves, click-through rate, viewer age demographics (such as `18–24` / Gen Z), or commercial brand-deal impact—which require owned YouTube Analytics, retention reviews, screened audience panels, and controlled upload tests.

### 2.3 How AI Was Used & Checked
* **Python (`pandas`, `numpy`):** Used for deterministic data cleaning, deduplication, era splits, bootstrap confidence intervals, and hygiene verification (not an AI model).
* **LLMs (Claude & Gemini):** Used for methodology auditing, spotting statistical artefacts (such as the row-level lag artefact), deck structuring, and slide drafting, with claims cross-checked against Python outputs and strict sample-size/observational limits.
* **Manual labeling:** FilterCopy's **66** titles were hand-labeled and spot-checked manually rather than labeled by AI.

---

## 3. Repository Structure & Quickstart

```text
├── data/
│   └── netflix_customer_churn.csv
├── outputs/
│   ├── summary_metrics.json
│   ├── scored_users.csv
│   └── retention_playbook.json
├── src/
│   ├── retention_engine.py
│   └── llm_playbook.py
├── index.html
├── requirements.txt
└── README.md
