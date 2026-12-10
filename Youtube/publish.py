import numpy as np
import pandas as pd

df = pd.read_csv("IN_youtube_trending_light.csv")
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

# Deduplicate to one row per unique video (peak views & first observed lag)
vid_df = (
    df.sort_values(["trend_dt", "view_count"])
    .groupby("video_id", as_index=False)
    .agg(
        channelTitle=("channelTitle", "first"),
        categoryId=("categoryId", "first"),
        peak_views=("view_count", "max"),
        trending_days=("trending_date", "nunique"),
        first_lag_hours=("lag_hours", "min"),
        med_likes_pv=("likes_per_view", "median"),
        med_comments_pv=("comments_per_view", "median"),
        pub_hour=("pub_hour", "first"),
        pub_dow=("pub_dow", "first"),
    )
)

print("Unique videos:", len(vid_df))
print("\nTop publish hours (median peak_views & count):")
print(
    vid_df.groupby("pub_hour")["peak_views"]
    .agg(["count", "median"])
    .sort_values("median", ascending=False)
    .head(10)
    .to_string()
)

print("\nPublish day of week (median peak_views & count):")
print(
    vid_df.groupby("pub_dow")["peak_views"]
    .agg(["count", "median"])
    .sort_values("median", ascending=False)
    .to_string()
)