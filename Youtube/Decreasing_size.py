import pandas as pd

# 1. Load the full dataset
df = pd.read_csv('IN_youtube_trending_data.csv')

# 2. Extract the text features Claude mentioned BEFORE dropping the heavy columns
df['tag_count'] = df['tags'].apply(lambda x: 0 if str(x) == '[None]' else len(str(x).split('|')))
df['title_length'] = df['title'].astype(str).str.len()
df['title_caps_ratio'] = df['title'].astype(str).apply(
    lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1)
)
df['has_description'] = df['description'].notna() & (df['description'].astype(str).str.strip() != '')

# 3. Drop the heavy columns that bloat file size
cols_to_drop = ['description', 'tags', 'thumbnail_link']
df_light = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# 4. Save the compressed file
df_light.to_csv('IN_youtube_trending_light.csv', index=False)
print(f"Done! New shape: {df_light.shape}")