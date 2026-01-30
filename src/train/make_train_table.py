from pathlib import Path
import pandas as pd

LABELED_PATH = Path("data/processed/pharmacy_seoul_labeled.parquet")
REGION_FEAT_PATH = Path("data/processed/region_trend_features.parquet")
PHARM_FEAT_PATH = Path("data/processed/pharmacy_features.parquet")

df = pd.read_parquet(LABELED_PATH)
region_feat = pd.read_parquet(REGION_FEAT_PATH)
pharm_feat = pd.read_parquet(PHARM_FEAT_PATH)

# join region features
merged = df.merge(region_feat, on=["개방자치단체코드", "snapshot_month"], how="left")

# join pharmacy features (관리번호 + snapshot_month)
merged = merged.merge(pharm_feat, on=["관리번호", "snapshot_month"], how="left")

target = "label_close_12m"

# region feature columns
exclude_region = {"개방자치단체코드", "snapshot_month"}
region_cols = [c for c in region_feat.columns if c not in exclude_region]

# pharmacy feature columns
pharm_cols = [c for c in pharm_feat.columns if c not in {"관리번호", "snapshot_month"}]

train_df = merged[region_cols + pharm_cols + [target, "snapshot_month"]].copy()

# 범주형(update_flag) 원핫
train_df = pd.get_dummies(train_df, columns=["update_flag"], dummy_na=False)

# NaN 처리
feature_cols = [c for c in train_df.columns if c not in [target, "snapshot_month"]]
train_df[feature_cols] = train_df[feature_cols].fillna(0)

out_path = Path("data/processed/train_table.parquet")
train_df.to_parquet(out_path, index=False)

print("Saved:", out_path)
print("rows:", len(train_df))
print("num_features:", len(feature_cols))
print("sample_features:", feature_cols[:20])
