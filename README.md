# OTT Retention & YouTube Trending Analysis

**Live OTT Dashboard:** [Netflix Dashboard](https://aashnology.github.io/ott-retention-engine/)

**YouTube Trending & FilterCopy analysis:** [YouTube Deck (PDF)](Youtube/Aashna_-_Pocket_Aces_final_v2.pdf)

This repository keeps both the Netflix OTT retention project and the YouTube Trending & FilterCopy analysis side by side, structured around a consolidated folder layout (`Netflix/` mirroring `Youtube/`).

---

## Part 1: Netflix OTT Retention Engine

### What Was the Dataset About
* Uses the Netflix customer churn dataset (`Netflix/data/netflix_customer_churn.csv`) with **5,000 subscriber records** across **14 attributes**.
* Covers **demographics** (`age`, `gender`, `region`), **subscription & billing** (`subscription_type`, `monthly_fee`, `payment_method`), **engagement & household lock-in** (`watch_hours`, `last_login_days`, `avg_watch_time_per_day`, `number_of_profiles`, `favorite_genre`, `device`), and the binary **`churned`** target.

### What Did I Interpret
* **Baseline risk:** Overall churn is **50.3%** (**2,515** of **5,000** users), putting **$27,907.47 MRR at risk** (**40.79%** of **$68,417.00** total MRR).
* **Inactivity & friction drivers:** Subscribers inactive for **30+ days** (**2,469** users) churn at **75.09%** (**1.49x** lift, **612.1** excess churners, **$23,291.81** MRR at risk). `Basic` plan users churn at **61.83%** (**1.23x** lift), and `Crypto` payment users churn at **59.7%** (**1.19x** lift, **$6,014.69** MRR at risk).
* **Scoring & action routing:** Because binge watch time is right-skewed, risk scores (`0–100`) weight inactivity (`last_login_days`, capped at 60 days, **40%**), household lock-in (`number_of_profiles`, **25%**), inverse percentile rank of `avg_watch_time_per_day` (**20%**), and inverse percentile rank of `watch_hours` (**15%**), flagging users scoring `55+` as at risk. First-match-wins action rules route **395** at-risk users to tier-downgrade offers out of **703** rule matches after involuntary payment-friction actions are evaluated first. Under an illustrative **25%** intervention save assumption (not an observed outcome), targeted actions protect **$6,976.87** MRR.

### What Tech Stacks Did I Use (Where Did I Use AI Too)
* **Core pipeline & dashboard:** Python (`pandas`, `numpy`), HTML5, Tailwind CSS, Chart.js, PapaParse, and static GitHub Pages hosting reading from `./outputs/*`.
* **Where I used AI (and guardrails):** Raw subscriber rows are never sent to an LLM. `retention_engine.py` compresses metrics into `summary_metrics.json` (~3 KB vs. ~546 KB CSV, `MAX_EXPAND = 2`). `llm_playbook.py` queries a local Ollama model (`llama3.2`, then `mistral`) at `temperature=0.1` with a **Pydantic v2** schema (`ExecutivePlaybook`), checks cited numbers against `summary_metrics.json` via `find_unverified_numbers` under `--strict`, and falls back deterministically when Ollama is offline (`"source": "deterministic_fallback"` in the committed playbook).

---

## Part 2: YouTube Trending & FilterCopy Analysis

### What Was the Dataset About
* Uses the India YouTube trending dataset (`IN_youtube_trending_data.csv`) containing **252,265 video-day rows** across **79,413** unique `video_id`s and **5,131** unique `channelTitle`s (**~3.18** rows per video), plus FilterCopy's **66** unique trending videos.
* Spans **46** active months—continuous from `2020-08` through `2024-04` (`2,392` rows / `958` unique videos in `2024-04`), followed by a **31-month gap** (`May 2024` to `Nov 2026`) and **988** rows (`566` unique videos across `2026-12-05` to `2026-12-09`, after YouTube retired its traditional public Trending page on July 21, 2025). Excluding those `988` late rows leaves **78,847** unique videos in the `Aug 2020 – Apr 2024` core window.

### What Did I Interpret
* **Deduplication & data traps:** Analyzing raw video-day rows distorts lag and duration patterns (row-level lag correlation was `+0.34`, vs. `0.03` at first trending appearance and `-0.07` at peak views per unique video). Raw CSV checks found **0** corrupted `video_id`s (`#NAME?` occurred in a spreadsheet view of the labeling file and was matched back by title across all **66** FilterCopy videos). Also noted: **10,639** negative lag rows sit between `-12.64h` and `0` (`0` below `-24h`), zero-dislike rows jump from **0.68%** pre-Dec 2021 to **98.52%** post-Dec 2021, and **1,699** rows have comments disabled while **2,321** have ratings disabled.
* **Associations, era drop & limits:** Across unique trending videos, channel presence correlates with views at first trending appearance at `ρ = 0.45`, and trending days correlate with peak views at `ρ = 0.31` (vs. `0.07` at first trending appearance). Within channels with `>= 10` unique videos, centered correlations with peak views are near zero for title length (`0.03`), caps ratio (`0.00`), and tag count (`0.04`), while unique-video category shares concentrate in **Entertainment** (`43%`), **People & Blogs** (`16%`), and **Music** (`10%`). Platform-wide median `comments_per_view` dropped from **0.182%** pre-Dec 2021 to **0.092%** Dec 2021 onward—with **FilterCopy** dropping from **0.129%** (`n=27`) to **0.052%** (`n=39`), alongside **The Viral Fever** (**0.280%** to **0.195%**), **The Screen Patti** (**0.254%** to **0.211%**), and **Dice Media** (**0.143%** pre-Dec 2021, `n=32`; `n=9` post-Dec 2021 too small for a stable comparison). Within FilterCopy's **66** hand-labeled titles, pooled medians are `0.103%` for listicles (`n=6`), `0.087%` for standalone sketches (`n=53`), and `0.070%` for series/multi-part (`n=7`), while Dec 2021 onward sits around `0.052%` across all three buckets and pre-Dec 2021 counts are very small (`n=3`, `n=23`, `n=1`). Public trending data cannot show why a video trends, watch time/retention, CTR, viewer age (`18–24` / Gen Z), or brand-deal lift without owned YouTube Analytics, retention reviews, screened panels, and controlled upload tests.

### What Tech Stacks Did I Use (Where Did I Use AI Too)
* **Analysis & presentation:** Python (`pandas`, `numpy`) in PyCharm for data cleaning, deduplication, era splits, bootstrap confidence intervals, and hygiene audits, paired with presentation/deck tools.
* **Where I used AI (and manual checks):** Claude and Gemini were used to audit methodology, catch statistical artefacts (such as the row-level lag correlation shift), structure the deck, and refine slide wording, with outputs verified against Python scripts and strict observational/sample-size limits. FilterCopy's **66** titles were labeled and spot-checked manually by hand rather than by AI.

---

## Folder Structure (`Netflix/` Mirroring `Youtube/`)

```text
├── Netflix/
│   ├── data/
│   │   └── netflix_customer_churn.csv
│   ├── outputs/
│   │   ├── summary_metrics.json
│   │   ├── scored_users.csv
│   │   └── retention_playbook.json
│   ├── src/
│   │   ├── retention_engine.py
│   │   └── llm_playbook.py
│   ├── index.html
│   └── requirements.txt
├── Youtube/
│   └── ... # scripts, summaries, labels, and deck
└── README.md
