import numpy as np
import pandas as pd

df = pd.read_csv("IN_youtube_trending_light.csv")
df["trend_dt"] = pd.to_datetime(df["trending_date"], errors="coerce", utc=True)
df["pub_dt"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True)
df["lag_hours"] = (df["trend_dt"] - df["pub_dt"]).dt.total_seconds() / 3600

# Deduplicate to one row per unique video_id
df_sorted = df.sort_values(["trend_dt", "view_count"], ascending=[True, True])
first_rows = df_sorted.groupby("video_id", as_index=False).first()
max_stats = df_sorted.groupby("video_id", as_index=False).agg(
    channelTitle=("channelTitle", "first"),
    categoryId=("categoryId", "first"),
    peak_views=("view_count", "max"),
    max_likes=("likes", "max"),
    max_comments=("comment_count", "max"),
    comments_disabled=("comments_disabled", "max"),
    trending_days=("trending_date", "nunique"),
)

vid = first_rows[
    ["video_id", "view_count", "lag_hours", "trend_dt", "title_length", "title_caps_ratio", "tag_count"]
].rename(columns={"view_count": "first_day_views", "lag_hours": "first_lag_hours"})
vid = vid.merge(max_stats, on="video_id", how="inner")

vid["likes_per_view"] = np.where(vid["peak_views"] > 0, vid["max_likes"] / vid["peak_views"], np.nan)
vid["comments_per_view"] = np.where(
    (vid["peak_views"] > 0) & (~vid["comments_disabled"]),
    vid["max_comments"] / vid["peak_views"],
    np.nan,
)
vid["era"] = np.where(vid["trend_dt"] < "2021-12-01", "Pre-Dec 2021", "Post-Dec 2021")

# 5. Category medians at video level + within-category rank check
print("=== 5. VIDEO-LEVEL CATEGORY SUMMARY (TOP 8 BY VIDEO COUNT) ===")
cat_vid = (
    vid.groupby("categoryId")
    .agg(
        unique_videos=("video_id", "nunique"),
        median_peak_views=("peak_views", "median"),
        median_first_day_views=("first_day_views", "median"),
        median_likes_pv=("likes_per_view", "median"),
        median_comments_pv=("comments_per_view", "median"),
    )
    .sort_values("unique_videos", ascending=False)
)
print(cat_vid.head(8).to_string())

# 6. Within-channel check (channels with >= 10 unique trending videos)
ch_counts = vid.groupby("channelTitle")["video_id"].nunique()
active_ch = ch_counts[ch_counts >= 10].index
vid_ch = vid[vid["channelTitle"].isin(active_ch)].copy()

# Center variables within each channel to remove channel-level baseline shifts
for col in ["peak_views", "title_length", "title_caps_ratio", "tag_count"]:
    vid_ch[f"{col}_centered"] = vid_ch[col] - vid_ch.groupby("channelTitle")[col].transform("median")

print("\n=== 6. WITHIN-CHANNEL CENTERED SPEARMAN CORRELATIONS WITH PEAK VIEWS (CH >= 10 VIDEOS) ===")
centered_cols = [
    "peak_views_centered",
    "title_length_centered",
    "title_caps_ratio_centered",
    "tag_count_centered",
]
print(vid_ch[centered_cols].corr(method="spearman")["peak_views_centered"].to_string())

# 7. Brand benchmark split by era + bootstrap 95% CI on median comments_per_view
def bootstrap_median_ci(series, n_boot=1000, seed=42):
    clean = series.dropna().to_numpy()
    if len(clean) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(clean, size=len(clean), replace=True)) for _ in range(n_boot)]
    return (float(np.median(clean)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))

print("\n=== 7. ERA BASELINE VS TARGET BRANDS (COMMENTS/VIEW & DISABLED %) ===")
era_base = (
    vid.groupby("era")
    .agg(
        all_videos=("video_id", "nunique"),
        comments_disabled_pct=("comments_disabled", lambda s: round(s.mean() * 100, 2)),
        platform_med_comments_pv=("comments_per_view", "median"),
    )
)
print(era_base.to_string())

target_brands = ["The Viral Fever", "The Screen Patti", "FilterCopy", "Dice Media"]
print("\nBrand breakdown by era (with bootstrap 95% CI on median comments_per_view):")
for b in target_brands:
    for era_name in ["Pre-Dec 2021", "Post-Dec 2021"]:
        sub = vid[(vid["channelTitle"] == b) & (vid["era"] == era_name)]
        if len(sub) == 0:
            continue
        med, lo, hi = bootstrap_median_ci(sub["comments_per_view"])
        dis_pct = round(sub["comments_disabled"].mean() * 100, 1)
        print(
            f"  {b:18s} | {era_name:13s} | n={len(sub):2d} | disabled={dis_pct:4.1f}% | "
            f"comments/view med={med:.5f} (95% CI: {lo:.5f} - {hi:.5f})"
        )

# Export FilterCopy's 66 titles for manual labeling
fc_titles = (
    df[df["channelTitle"] == "FilterCopy"]
    .sort_values("trend_dt")
    .groupby("video_id", as_index=False)
    .agg(
        first_trend_date=("trend_dt", "min"),
        title=("title", "first"),
        peak_views=("view_count", "max"),
        comments_per_view=("comment_count", lambda s: np.nan),
    )
)
# Compute accurate comments_per_view per video for FilterCopy
fc_agg = (
    df[df["channelTitle"] == "FilterCopy"]
    .groupby("video_id", as_index=False)
    .agg(
        first_trend_date=("trend_dt", "min"),
        title=("title", "first"),
        peak_views=("view_count", "max"),
        max_comments=("comment_count", "max"),
        comments_disabled=("comments_disabled", "max"),
    )
)
fc_agg["comments_per_view"] = np.where(
    (fc_agg["peak_views"] > 0) & (~fc_agg["comments_disabled"]),
    fc_agg["max_comments"] / fc_agg["peak_views"],
    np.nan,
)
fc_agg["format_label"] = ""  # Fill manually: series_episode, standalone_sketch, other
fc_agg.to_csv("filtercopy_titles_to_label.csv", index=False)
print(f"\nSaved {len(fc_agg)} FilterCopy unique videos to filtercopy_titles_to_label.csv for manual labeling.")