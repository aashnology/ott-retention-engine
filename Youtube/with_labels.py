import pandas as pd

fc = pd.read_csv("filtercopy_titles_to_label.csv")
fc["format_clean"] = fc["format_label"].astype(str).str.strip()

print(
    fc.groupby("format_clean")
    .agg(
        videos=("video_id", "nunique"),
        median_peak_views=("peak_views", "median"),
        median_comments_pv=("comments_per_view", "median"),
    )
    .sort_values("videos", ascending=False)
    .to_string()
)