from pathlib import Path
import pandas as pd

base = Path("data/raw/6110000")
pharm_path = next(base.glob("**/*_약국.csv"), None)
if pharm_path is None:
    raise FileNotFoundError("약국 CSV를 찾지 못했습니다. raw 폴더를 확인하세요.")

def read_csv_any(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949", low_memory=False)

df = read_csv_any(pharm_path)

# ---- 최소 컬럼만 남겨서 '분석용'으로 만들기 ----
keep = [
    "관리번호",
    "개방자치단체코드",
    "인허가일자",
    "인허가취소일자",
    "폐업일자",
    "영업상태명",
    "상세영업상태명",
    "소재지전체주소",
    "도로명전체주소",
    "사업장명",
    "업태구분명",
    "좌표정보x(epsg5174)",
    "좌표정보y(epsg5174)",
    "최종수정시점",
    "데이터갱신구분",
    "데이터갱신일자",
]
keep = [c for c in keep if c in df.columns]
out = df[keep].copy()

# ---- 날짜 파싱 ----
date_cols = ["인허가일자", "인허가취소일자", "폐업일자", "최종수정시점", "데이터갱신일자"]
for c in date_cols:
    if c in out.columns:
        out[c] = pd.to_datetime(out[c], errors="coerce")

# ---- 중복 관리번호가 있으면 최신 수정 건만 남김(스냅샷 정리) ----
if "관리번호" in out.columns and "최종수정시점" in out.columns:
    out = out.sort_values("최종수정시점").drop_duplicates("관리번호", keep="last")

out_dir = Path("data/interim")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "pharmacy_seoul_interim.parquet"
out.to_parquet(out_path, index=False)

print("Saved:", out_path)
print("rows:", len(out), "cols:", len(out.columns))
print("date range (인허가일자):", out["인허가일자"].min(), "->", out["인허가일자"].max())
print("date range (폐업일자):", out["폐업일자"].min(), "->", out["폐업일자"].max())
print(out.head(3).to_string(index=False))
