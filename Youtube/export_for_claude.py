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
df["pub_hour"] = df["pub_dt"].dt.hour
df["pub_dow"] = df["pub_dt"].dt.day_name()

valid_views = df["view_count"] > 0
df["likes_per_view"] = np.where(valid_views, df["likes"] / df["view_count"], np.nan)
df["comments_per_view"] = np.where(
    valid_views & (~df["comments_disabled"]), df["comment_count"] / df["view_count"], np.nan
)

df["category_name"] = df["categoryId"].map(lambda x: cat_map.get(x, ("Unknown", None))[0])
df["assignable"] = df["categoryId"].map(lambda x: cat_map.get(x, ("Unknown", None))[1])

video_days = df.groupby("video_id").size().rename("trending_days_count")
df = df.merge(video_days, on="video_id", how="left")

# 1. Category summary (tiny)
cat_summary = (
    df.groupby(["categoryId", "category_name", "assignable"], dropna=False)
    .agg(
        rows=("video_id", "count"),
        unique_videos=("video_id", "nunique"),
        median_views=("view_count", "median"),
        median_likes_pv=("likes_per_view", "median"),
        median_comments_pv=("comments_per_view", "median"),
    )
    .reset_index()
    .sort_values("rows", ascending=False)
)
cat_summary.to_csv("summary_categories.csv", index=False)

# 2. Target brands & top peer channels summary (tiny)
target_mask = df["channelTitle"].str.contains(
    "FilterCopy|Dice Media|Pocket Aces|The Viral Fever|The Screen Patti|Gobble",
    case=False,
    na=False,
)
top_channels = df["channelTitle"].value_counts().head(25).index
brand_summary = (
    df[target_mask | df["channelTitle"].isin(top_channels)]
    .groupby(["channelTitle", "category_name"], dropna=False)
    .agg(
        rows=("video_id", "count"),
        unique_videos=("video_id", "nunique"),
        median_views=("view_count", "median"),
        median_likes_pv=("likes_per_view", "median"),
        median_comments_pv=("comments_per_view", "median"),
    )
    .reset_index()
    .sort_values(["channelTitle", "rows"], ascending=[True, False])
)
brand_summary.to_csv("summary_channels.csv", index=False)

# 3. Publish day & hour summary (tiny)
timing_summary = (
    df.groupby(["pub_dow", "pub_hour"], dropna=False)
    .agg(
        rows=("video_id", "count"),
        unique_videos=("video_id", "nunique"),
        median_views=("view_count", "median"),
        median_lag_hours=("lag_hours", "median"),
    )
    .reset_index()
)
timing_summary.to_csv("summary_timing.csv", index=False)

# 4. Deduplicated video-level sample (10,000 rows = ~0.5 MB) for scatter/distribution checks
vid_sample = (
    df.sort_values(["trend_dt", "view_count"])
    .groupby("video_id", as_index=False)
    .agg(
        categoryId=("categoryId", "first"),
        channelTitle=("channelTitle", "first"),
        peak_views=("view_count", "max"),
        trending_days_count=("trending_days_count", "first"),
        lag_hours=("lag_hours", "min"),
        likes_per_view=("likes_per_view", "median"),
        comments_per_view=("comments_per_view", "median"),
        title_length=("title_length", "first"),
        title_caps_ratio=("title_caps_ratio", "first"),
        tag_count=("tag_count", "first"),
    )
    .sample(n=min(10000, df["video_id"].nunique()), random_state=42)
)
vid_sample.to_csv("sample_unique_videos.csv", index=False)

print("Exported small files successfully!")