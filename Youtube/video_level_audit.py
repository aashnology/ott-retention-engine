import json
import numpy as np
import pandas as pd

df = pd.read_csv("IN_youtube_trending_light.csv")
with open("IN_category_id.json", encoding="utf-8") as f:
    cats = json.load(f)

cat_map = {
    int(item["id"]): (
        item["snippet"]["title"],
        item["snippet"]["assignable"],
    )
    for item in cats["items"]
}

df["trend_dt"] = pd.to_datetime(df["trending_date"], errors="coerce")
df["pub_dt"] = pd.to_datetime(df["publishedAt"], errors="coerce")
df["lag_hours"] = (df["trend_dt"] - df["pub_dt"]).dt.total_seconds() / 3600

# Fix truncated Pets & Animals label if present and verify exact counts
df["category_name"] = df["categoryId"].map(lambda x: cat_map.get(x, ("Unknown", None))[0])

print("=== 1. DATE COVERAGE & PARSING HEALTH ===")
print("Unparsed trend_dt:", int(df["trend_dt"].isna().sum()))
print("Unparsed pub_dt:", int(df["pub_dt"].isna().sum()))
print("Negative lag_hours rows:", int((df["lag_hours"] < 0).sum()))
print("Active months (YYYY-MM) in trending_date:", df["trend_dt"].dt.to_period("M").nunique())
print("Min / Max trending_date:", df["trend_dt"].min(), "to", df["trend_dt"].max())
print("\nRows per year (trending_date):")
print(df["trend_dt"].dt.year.value_counts().sort_index().to_string())

print("\n=== 2. EXACT CATEGORY ROW & UNIQUE VIDEO COUNTS ===")
cat_exact = (
    df.groupby(["categoryId", "category_name"])
    .agg(rows=("video_id", "count"), unique_videos=("video_id", "nunique"))
    .sort_values("rows", ascending=False)
)
print(cat_exact.to_string())

# Deduplicate to one row per unique video_id
# First sort chronologically so 'first' captures earliest trending appearance and 'max' captures peak views
df_sorted = df.sort_values(["trend_dt", "view_count"], ascending=[True, True])

vid = df_sorted.groupby("video_id", as_index=False).agg(
    channelTitle=("channelTitle", "first"),
    categoryId=("categoryId", "first"),
    category_name=("category_name", "first"),
    peak_views=("view_count", "max"),
    max_likes=("likes", "max"),
    max_comments=("comment_count", "max"),
    comments_disabled=("comments_disabled", "max"),
    trending_days=("trending_date", "nunique"),
    first_lag_hours=("lag_hours", "min"),
    title_length=("title_length", "first"),
    title_caps_ratio=("title_caps_ratio", "first"),
    tag_count=("tag_count", "first"),
    first_trend_dt=("trend_dt", "min"),
)

vid["likes_per_view"] = np.where(vid["peak_views"] > 0, vid["max_likes"] / vid["peak_views"], np.nan)
vid["comments_per_view"] = np.where(
    (vid["peak_views"] > 0) & (~vid["comments_disabled"]),
    vid["max_comments"] / vid["peak_views"],
    np.nan,
)

# Non-circular channel presence: unique trending videos per channel
ch_unique_vids = vid.groupby("channelTitle")["video_id"].nunique()
vid["channel_unique_trending_videos"] = vid["channelTitle"].map(ch_unique_vids)

# Within-channel rank (percentile of peak_views within the creator's own videos)
vid["within_channel_view_pct"] = vid.groupby("channelTitle")["peak_views"].rank(pct=True)

# Within-category rank (percentile of peak_views within category)
vid["within_category_view_pct"] = vid.groupby("categoryId")["peak_views"].rank(pct=True)

print("\n=== 3. VIDEO-LEVEL SPEARMAN CORRELATIONS WITH PEAK_VIEWS ===")
num_cols = [
    "peak_views",
    "channel_unique_trending_videos",
    "trending_days",
    "first_lag_hours",
    "likes_per_view",
    "comments_per_view",
    "title_length",
    "title_caps_ratio",
    "tag_count",
]
print(vid[num_cols].corr(method="spearman")["peak_views"].sort_values(ascending=False).to_string())

print("\n=== 4. PRE VS POST DEC 2021 (VIDEO-LEVEL MEDIANS) ===")
vid["era"] = np.where(vid["first_trend_dt"] < "2021-12-01", "Pre-Dec 2021", "Post-Dec 2021")
print(
    vid.groupby("era")[["peak_views", "trending_days", "first_lag_hours", "likes_per_view", "comments_per_view"]]
    .agg(["count", "median"])
    .to_string()
)

print("\n=== 5. BRAND BENCHMARK (UNIQUE VIDEOS, NOT ROWS) ===")
brands = [
    "FilterCopy",
    "Dice Media",
    "The Viral Fever",
    "The Screen Patti",
    "Pocket Aces",
]
brand_vid = vid[vid["channelTitle"].isin(brands)]
print(
    brand_vid.groupby("channelTitle")
    .agg(
        unique_videos=("video_id", "nunique"),
        median_peak_views=("peak_views", "median"),
        median_trending_days=("trending_days", "median"),
        median_first_lag_hrs=("first_lag_hours", "median"),
        median_likes_pv=("likes_per_view", "median"),
        median_comments_pv=("comments_per_view", "median"),
    )
    .sort_values("unique_videos", ascending=False)
    .to_string()
)