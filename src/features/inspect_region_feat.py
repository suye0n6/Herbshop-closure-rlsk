import pandas as pd

p = "data/processed/region_trend_features.parquet"
df = pd.read_parquet(p)

print("path:", p)
print("shape:", df.shape)
print("columns:", list(df.columns)[:50])
print(df.head(3).to_string(index=False))
