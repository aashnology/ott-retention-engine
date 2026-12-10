import re
import numpy as np
import pandas as pd

# Read from the RAW CSV so thumbnail_link and raw strings are intact
raw = pd.read_csv("IN_youtube_trending_data.csv", dtype=str)

# 1. Inspect corrupted video_id values (like '#NAME?') & try recovering from thumbnail_link
bad_id_mask = raw["video_id"].isna() | (raw["video_id"].str.strip() == "") | (raw["video_id"].str.strip() == "#NAME?")
print("=== 1. CORRUPTED VIDEO_ID AUDIT ===")
print("Total rows in raw CSV:", len(raw))
print("Corrupted/missing video_id rows:", int(bad_id_mask.sum()))
print("Unique channelTitles affected by bad video_id:", raw.loc[bad_id_mask, "channelTitle"].nunique())
print(raw.loc[bad_id_mask, "channelTitle"].value_counts().head(10).to_string())

# Standard YouTube thumbnail URLs follow .../vi/<VIDEO_ID>/...
def extract_yt_id_from_thumb(url):
    if not isinstance(url, str):
        return None
    m = re.search(r"/vi/([A-Za-z0-9_-]{11})/", url)
    return m.group(1) if m else None

recovered = raw.loc[bad_id_mask, "thumbnail_link"].apply(extract_yt_id_from_thumb)
print("Recoverable 11-char IDs from thumbnail_link:", int(recovered.notna().sum()), "of", int(bad_id_mask.sum()))

# Apply recovered IDs where available; keep distinct placeholder keys for unrecovered bad rows so they don't merge
raw["video_id_clean"] = raw["video_id"]
raw.loc[bad_id_mask & recovered.notna(), "video_id_clean"] = recovered[recovered.notna()]
still_bad = bad_id_mask & raw["video_id_clean"].apply(
    lambda x: pd.isna(x) or str(x).strip() in ("", "#NAME?")
)
raw.loc[still_bad, "video_id_clean"] = [f"UNRECOVERED_{i}" for i in range(int(still_bad.sum()))]

print("Unique video_id BEFORE fix:", raw["video_id"].nunique(dropna=False))
print("Unique video_id_clean AFTER fix:", raw["video_id_clean"].nunique())

# 2. Inspect raw trending_date strings, especially around 2026 / late dates
print("\n=== 2. RAW TRENDING_DATE INSPECTION (2024-05 ONWARD OR NON-STANDARD) ===")
raw["trend_parsed"] = pd.to_datetime(raw["trending_date"], errors="coerce")
late_or_2026 = raw[raw["trend_parsed"] >= "2024-05-01"]
print("Rows from 2024-05-01 onward:", len(late_or_2026))
print("Sample raw trending_date strings in late/2026 rows:")
print(late_or_2026["trending_date"].value_counts().head(20).to_string())
print("Any unparseable trending_date strings?:", int(raw["trend_parsed"].isna().sum()))

# 3. Recompute "views at first trending appearance" (not "first-day views") & within-era format check
raw["view_count_num"] = pd.to_numeric(raw["view_count"], errors="coerce")
raw["comment_count_num"] = pd.to_numeric(raw["comment_count"], errors="coerce")
raw["comments_disabled_bool"] = raw["comments_disabled"].astype(str).str.lower().eq("true")
raw["trend_dt"] = pd.to_datetime(raw["trending_date"], errors="coerce", utc=True)

# Exclude suspected late/post-removal rows (e.g., after 2024-04-30) when checking core window
core_window = raw[raw["trend_dt"] <= "2024-04-30 23:59:59+00:00"].copy()
core_sorted = core_window.sort_values(["trend_dt", "view_count_num"], ascending=[True, True])

first_trend_obs = (
    core_sorted.groupby("video_id_clean", as_index=False)
    .first()[["video_id_clean", "channelTitle", "trend_dt", "view_count_num"]]
    .rename(columns={"trend_dt": "first_trending_dt", "view_count_num": "views_at_first_trend"})
)

peak_obs = (
    core_sorted.groupby("video_id_clean", as_index=False)
    .agg(
        peak_views=("view_count_num", "max"),
        max_comments=("comment_count_num", "max"),
        comments_disabled=("comments_disabled_bool", "max"),
        trending_appearances=("trending_date", "nunique"),
    )
)

vid_clean = first_trend_obs.merge(peak_obs, on="video_id_clean", how="inner")
vid_clean["era"] = np.where(
    vid_clean["first_trending_dt"] < "2021-12-01 00:00:00+00:00",
    "Pre-Dec 2021",
    "Post-Dec 2021 (to Apr 2024)",
)
vid_clean["comments_per_view"] = np.where(
    (vid_clean["peak_views"] > 0) & (~vid_clean["comments_disabled"]),
    vid_clean["max_comments"] / vid_clean["peak_views"],
    np.nan,
)

print("\n=== 3. CORE WINDOW (THROUGH APR 2024) UNIQUE VIDEOS & ERA BENCHMARK ===")
print("Unique videos in core window (through Apr 2024):", len(vid_clean))
print(
    vid_clean.groupby(["era", "channelTitle"])
    .filter(lambda g: g["channelTitle"].iloc[0] in ["FilterCopy", "The Viral Fever", "The Screen Patti", "Dice Media"])
    .groupby(["era", "channelTitle"])
    .agg(
        unique_videos=("video_id_clean", "nunique"),
        med_views_at_first_trend=("views_at_first_trend", "median"),
        med_peak_views=("peak_views", "median"),
        med_comments_pv=("comments_per_view", "median"),
    )
    .to_string()
)