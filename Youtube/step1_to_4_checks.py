import numpy as np
import pandas as pd

df = pd.read_csv("IN_youtube_trending_light.csv")

df["trend_dt"] = pd.to_datetime(df["trending_date"], errors="coerce", utc=True)
df["pub_dt"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True)

# 1. Gap check using integer month index (avoids Period/MonthEnd TypeError)
trend_naive = df["trend_dt"].dt.tz_localize(None)
ym_period = trend_naive.dt.to_period("M")
active_months = (
    df.assign(ym=ym_period)
    .groupby("ym")
    .agg(rows=("video_id", "count"), unique_videos=("video_id", "nunique"))
    .sort_index()
)

print("=== 1. MONTH GAPS (> 1 MONTH STEP) ===")
month_nums = active_months.index.year * 12 + active_months.index.month
diffs = month_nums.to_series().diff()
gap_positions = [i for i, d in enumerate(diffs) if pd.notna(d) and d > 1]
for pos in gap_positions:
    prev_m = active_months.index[pos - 1]
    curr_m = active_months.index[pos]
    missing_months = int(diffs.iloc[pos]) - 1
    print(f"  Gap from {prev_m} to {curr_m} ({missing_months} missing month(s))")

# 2. Negative lag check against -24h bound & day bucketing
df["lag_hours"] = (df["trend_dt"] - df["pub_dt"]).dt.total_seconds() / 3600
neg_lags = df[df["lag_hours"] < 0]["lag_hours"]

print("\n=== 2. NEGATIVE LAGS & BOUND CHECK ===")
print("Total negative lag rows:", len(neg_lags))
print("Min negative lag (hours):", neg_lags.min() if len(neg_lags) else None)
print("Rows below -24h:", int((neg_lags < -24).sum()))
print("Rows between -24h and 0h:", int(((neg_lags >= -24) & (neg_lags < 0)).sum()))

# Deduplicate to one row per unique video_id
df_sorted = df.sort_values(["trend_dt", "view_count"], ascending=[True, True])
first_rows = df_sorted.groupby("video_id", as_index=False).first()
max_stats = df_sorted.groupby("video_id", as_index=False).agg(
    channelTitle=("channelTitle", "first"),
    categoryId=("categoryId", "first"),
    peak_views=("view_count", "max"),
    trending_days=("trending_date", "nunique"),
)

vid = first_rows[
    ["video_id", "view_count", "lag_hours", "pub_dt", "trend_dt"]
].rename(columns={"view_count": "first_day_views", "lag_hours": "first_lag_hours"})
vid = vid.merge(max_stats, on="video_id", how="inner")

def bucket_lag_days(hrs):
    if pd.isna(hrs):
        return "Unknown"
    days = hrs / 24.0
    if days < 1:
        return "<1 day"
    elif days < 2:
        return "1-2 days"
    else:
        return "2+ days"

vid["lag_bucket"] = vid["first_lag_hours"].apply(bucket_lag_days)

# 3. Convert publish time to IST (UTC+5:30) with minimum-count threshold
pub_ist = vid["pub_dt"].dt.tz_convert("Asia/Kolkata")
vid["pub_ist_hour"] = pub_ist.dt.hour
vid["pub_ist_dow"] = pub_ist.dt.day_name()

timing_ist = (
    vid.groupby(["pub_ist_dow", "pub_ist_hour"], observed=False)
    .agg(
        unique_videos=("video_id", "nunique"),
        median_first_day_views=("first_day_views", "median"),
        median_peak_views=("peak_views", "median"),
    )
    .reset_index()
)

timing_ist_filtered = timing_ist[timing_ist["unique_videos"] >= 50].sort_values(
    "median_first_day_views", ascending=False
)

print("\n=== 3. TOP IST PUBLISH DAY-HOURS (MIN 50 UNIQUE VIDEOS) ===")
print(timing_ist_filtered.head(15).to_string(index=False))
timing_ist.to_csv("summary_timing_ist.csv", index=False)

# 4. First-trend-day views vs peak views correlations
feat_cols = df.groupby("video_id", as_index=False)[
    ["title_length", "title_caps_ratio", "tag_count"]
].first()
vid = vid.merge(feat_cols, on="video_id", how="left")

ch_uniques = vid.groupby("channelTitle")["video_id"].nunique()
vid["channel_unique_videos"] = vid["channelTitle"].map(ch_uniques)

print("\n=== 4. FIRST-DAY VIEWS VS PEAK VIEWS CORRELATIONS (SPEARMAN) ===")
corr_targets = ["first_day_views", "peak_views"]
corr_features = [
    "channel_unique_videos",
    "trending_days",
    "first_lag_hours",
    "title_length",
    "title_caps_ratio",
    "tag_count",
]
print(vid[corr_targets + corr_features].corr(method="spearman")[corr_targets].to_string())

print("\n=== LAG BUCKET SUMMARY (UNIQUE VIDEOS) ===")
print(
    vid.groupby("lag_bucket")[["first_day_views", "peak_views", "trending_days"]]
    .agg(["count", "median"])
    .to_string()
)