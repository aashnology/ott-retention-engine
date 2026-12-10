import pandas as pd
import numpy as np

df = pd.read_csv("IN_youtube_trending_light.csv")

# Parse timestamps safely
df["trend_dt"] = pd.to_datetime(df["trending_date"], errors="coerce")
df["pub_dt"] = pd.to_datetime(df["publishedAt"], errors="coerce")

# 1. Lag from publish to first trending appearance (in hours)
df["lag_hours"] = (df["trend_dt"] - df["pub_dt"]).dt.total_seconds() / 3600

# 2. Engagement rates (guard against zero views and disabled flags)
valid_views = df["view_count"] > 0
df["likes_per_view"] = np.where(valid_views, df["likes"] / df["view_count"], np.nan)
df["comments_per_view"] = np.where(
    valid_views & (~df["comments_disabled"]), df["comment_count"] / df["view_count"], np.nan
)

# 3. Channel size proxy (total trending rows per channel)
channel_counts = df["channelTitle"].value_counts()
df["channel_trend_days"] = df["channelTitle"].map(channel_counts)
df["channel_size_tier"] = pd.qcut(
    df["channel_trend_days"], q=3, labels=["Small/Low-Freq", "Mid", "High-Freq/Big"]
)

# 4. Trending duration per unique video
video_days = df.groupby("video_id").size().rename("trending_days_count")
df = df.merge(video_days, on="video_id", how="left")

# 5. Publish hour & day of week
df["pub_hour"] = df["pub_dt"].dt.hour
df["pub_dow"] = df["pub_dt"].dt.day_name()

print("=== 1. CORRELATIONS (SPEARMAN, EXCLUDING DISABLED/NULLS) ===")
cols = [
    "view_count",
    "likes_per_view",
    "comments_per_view",
    "lag_hours",
    "trending_days_count",
    "title_length",
    "title_caps_ratio",
    "tag_count",
    "channel_trend_days",
]
print(df[cols].corr(method="spearman")["view_count"].sort_values(ascending=False).to_string())

print("\n=== 2. LIKES & COMMENTS PER VIEW BY TOP CATEGORIES ===")
top_cats = df["categoryId"].value_counts().head(6).index
print(
    df[df["categoryId"].isin(top_cats)]
    .groupby("categoryId")[["likes_per_view", "comments_per_view", "view_count"]]
    .median()
    .to_string()
)

print("\n=== 3. TRENDING DAYS VS MEDIAN VIEWS & COMMENTS/VIEW ===")
print(
    df.groupby(pd.cut(df["trending_days_count"], bins=[0, 1, 3, 7, 100]))[
        ["view_count", "comments_per_view", "likes_per_view"]
    ]
    .median()
    .to_string()
)

print("\n=== 4. CHANNEL SIZE TIER VS VIEWS & ENGAGEMENT ===")
print(
    df.groupby("channel_size_tier", observed=False)[
        ["view_count", "likes_per_view", "comments_per_view"]
    ]
    .median()
    .to_string()
)