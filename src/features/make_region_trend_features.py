from pathlib import Path
import pandas as pd
import numpy as np

LABELED_PATH = Path("data/processed/pharmacy_seoul_labeled.parquet")

df = pd.read_parquet(LABELED_PATH)
df = df[["개방자치단체코드", "snapshot_month", "인허가일자", "폐업일자"]].copy()

df["is_active"] = (
    (df["인허가일자"] <= df["snapshot_month"]) &
    ((df["폐업일자"].isna()) | (df["폐업일자"] > df["snapshot_month"]))
).astype(int)

monthly = (
    df.groupby(["개방자치단체코드", "snapshot_month"], as_index=False)
      .agg(active_cnt=("is_active", "sum"))
      .sort_values(["개방자치단체코드", "snapshot_month"])
)

def slope_last_n(vals):
    y = np.array(vals)
    x = np.arange(len(y))
    return np.polyfit(x, y, 1)[0]

def add_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("snapshot_month").copy()

    # scale 보정
    g["active_cnt_log"] = np.log1p(g["active_cnt"])

    # 변화량
    g["mom_change"] = g["active_cnt"] - g["active_cnt"].shift(1)
    g["yoy_change"] = g["active_cnt"] - g["active_cnt"].shift(12)
    g["pct_change_12m"] = (g["active_cnt"] - g["active_cnt"].shift(12)) / (g["active_cnt"].shift(12) + 1)

    # 롤링 통계
    g["rolling_mean_3m"] = g["active_cnt"].rolling(3).mean()
    g["rolling_mean_6m"] = g["active_cnt"].rolling(6).mean()
    g["rolling_std_6m"] = g["active_cnt"].rolling(6).std()

    g["min_12m"] = g["active_cnt"].rolling(12).min()
    g["max_12m"] = g["active_cnt"].rolling(12).max()

    # 추세
    g["trend_slope_12m"] = g["active_cnt"].rolling(12).apply(slope_last_n, raw=False)
    g["trend_slope_24m"] = g["active_cnt"].rolling(24).apply(slope_last_n, raw=False)

    # 기존 피처 유지
    g["net_change_12m"] = g["active_cnt"] - g["active_cnt"].shift(12)
    g["volatility_12m"] = g["active_cnt"].rolling(12).std()

    return g

features = (
    monthly.groupby("개방자치단체코드", group_keys=True)
           .apply(add_features)
           .reset_index(level=0)  # 그룹키를 컬럼으로 내림
)

out_path = Path("data/processed/region_trend_features.parquet")
features.to_parquet(out_path, index=False)

num_region_features = len([c for c in features.columns if c not in ["개방자치단체코드", "snapshot_month"]])

print("Saved:", out_path)
print("shape:", features.shape)
print("num_region_features:", num_region_features)
print("columns:", list(features.columns))
