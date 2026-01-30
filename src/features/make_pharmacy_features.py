from pathlib import Path
import pandas as pd
import numpy as np

LABELED_PATH = Path("data/processed/pharmacy_seoul_labeled.parquet")
OUT_PATH = Path("data/processed/pharmacy_features.parquet")

df = pd.read_parquet(LABELED_PATH)

# --- 어떤 컬럼이 있는지 확인 (로그) ---
print("labeled columns sample:", list(df.columns)[:40])

needed = ["관리번호", "snapshot_month", "인허가일자", "최종수정시점", "데이터갱신구분", "소재지전체주소"]
missing = [c for c in needed if c not in df.columns]
if missing:
    raise KeyError(f"Required columns missing: {missing}")

base = df[needed].copy()

# 1) 업력(개월)
base["tenure_months"] = (
    (base["snapshot_month"].dt.to_period("M").astype(int) - base["인허가일자"].dt.to_period("M").astype(int))
).astype("float")
base.loc[base["tenure_months"] < 0, "tenure_months"] = np.nan
base["tenure_months"] = base["tenure_months"].fillna(0)

# 2) 주소 길이(결측이면 0)
addr = base["소재지전체주소"].fillna("")
base["addr_len"] = addr.str.len().astype(int)

# 3) 최종수정시점 최근성(일수)
base["update_recency_days"] = (base["snapshot_month"] - base["최종수정시점"]).dt.days
base["update_recency_days"] = base["update_recency_days"].fillna(99999).clip(lower=0)

# 4) 데이터갱신구분
base["update_flag"] = base["데이터갱신구분"].fillna("UNK").astype(str)

# (옵션) 전화번호/재개업일자 있으면 추가 (없어도 동작)
if "소재지전화" in df.columns:
    base["has_phone"] = df["소재지전화"].notna().astype(int)
else:
    base["has_phone"] = 0

if "재개업일자" in df.columns:
    base["is_reopened"] = df["재개업일자"].notna().astype(int)
else:
    base["is_reopened"] = 0

out = base[[
    "관리번호",
    "snapshot_month",
    "tenure_months",
    "addr_len",
    "update_recency_days",
    "update_flag",
    "has_phone",
    "is_reopened",
]].copy()

out.to_parquet(OUT_PATH, index=False)

print("Saved:", OUT_PATH)
print("shape:", out.shape)
print(out.head(3).to_string(index=False))
