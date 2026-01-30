from pathlib import Path
import pandas as pd

# -----------------------------
# 설정
# -----------------------------
INTERIM_PATH = Path("data/interim/pharmacy_seoul_interim.parquet")
HORIZON_MONTHS = 12

# -----------------------------
# 데이터 로드
# -----------------------------
df = pd.read_parquet(INTERIM_PATH)

# 날짜 컬럼 보장
df["인허가일자"] = pd.to_datetime(df["인허가일자"], errors="coerce")
df["폐업일자"] = pd.to_datetime(df["폐업일자"], errors="coerce")

# -----------------------------
# 기준 시점 T 만들기 (월 단위)
# -----------------------------
# 인허가일자 ~ 최종수정시점 범위에서 월 스냅샷 생성
min_date = df["인허가일자"].min()
max_date = df["최종수정시점"].max()

snapshot_months = pd.date_range(
    start=min_date.to_period("M").to_timestamp(),
    end=max_date.to_period("M").to_timestamp(),
    freq="MS"
)

# -----------------------------
# 스냅샷 테이블 생성
# -----------------------------
records = []

for T in snapshot_months:
    # T 시점에 "영업 중"인 약국만 대상
    active = df[
        (df["인허가일자"] <= T) &
        ((df["폐업일자"].isna()) | (df["폐업일자"] > T))
    ].copy()

    if active.empty:
        continue

    # 라벨: T 이후 12개월 내 폐업 여부
    horizon_end = T + pd.DateOffset(months=HORIZON_MONTHS)

    active["label_close_12m"] = (
        active["폐업일자"].notna() &
        (active["폐업일자"] > T) &
        (active["폐업일자"] <= horizon_end)
    ).astype(int)

    active["snapshot_month"] = T

    records.append(active)

labeled = pd.concat(records, ignore_index=True)

# -----------------------------
# 저장
# -----------------------------
out_dir = Path("data/processed")
out_dir.mkdir(parents=True, exist_ok=True)

out_path = out_dir / "pharmacy_seoul_labeled.parquet"
labeled.to_parquet(out_path, index=False)

print("Saved:", out_path)
print("rows:", len(labeled))
print("label distribution:")
print(labeled["label_close_12m"].value_counts())
print("snapshot range:",
      labeled["snapshot_month"].min(),
      "->",
      labeled["snapshot_month"].max())
