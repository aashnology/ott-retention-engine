import json
import pandas as pd

# Update the filename below if you saved the slim file under a different name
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

print("=== 1. UNIT & VOLUME ===")
print("Total rows (video-days):", len(df))
print("Unique videos:", df["video_id"].nunique())
print("Unique channels:", df["channelTitle"].nunique())
print("Avg trending days per video:", round(len(df) / df["video_id"].nunique(), 2))

print("\n=== 2. DATES & DISLIKES ===")
df["trend_dt"] = pd.to_datetime(df["trending_date"], errors="coerce")
print("Trending date min/max:", df["trend_dt"].min(), "to", df["trend_dt"].max())
pre_dec21 = df[df["trend_dt"] < "2021-12-01"]
post_dec21 = df[df["trend_dt"] >= "2021-12-01"]
print("Pre-Dec 2021 zero-dislike %:", round((pre_dec21["dislikes"] == 0).mean() * 100, 2))
print("Post-Dec 2021 zero-dislike %:", round((post_dec21["dislikes"] == 0).mean() * 100, 2))
print("Comments disabled rows:", int(df["comments_disabled"].sum()))
print("Ratings disabled rows:", int(df["ratings_disabled"].sum()))

print("\n=== 3. CATEGORIES ===")
df["category_name"] = df["categoryId"].map(lambda x: cat_map.get(x, ("Unknown", None))[0])
df["assignable"] = df["categoryId"].map(lambda x: cat_map.get(x, ("Unknown", None))[1])
print(df.groupby(["categoryId", "category_name", "assignable"]).size().sort_values(ascending=False).to_string())

print("\n=== 4. BRAND CHECK ===")
mask = df["channelTitle"].str.contains(
    "FilterCopy|Dice Media|Pocket Aces|Gobble|Nutshell|TVF|The Viral Fever|TSP|The Screen Patti",
    case=False,
    na=False,
)
print(df[mask]["channelTitle"].value_counts().to_string())