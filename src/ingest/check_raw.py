from pathlib import Path
import pandas as pd

base = Path("data/raw/6110000")
target = base.glob("**/*_약국.csv")

target = next(target, None)
if target is None:
    raise FileNotFoundError("약국 CSV를 찾지 못했습니다. scan_services.py 출력에 있는 파일명이 맞는지 확인하세요.")

def read_csv_any(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949", low_memory=False)

df = read_csv_any(target)

print("Reading:", target)
print("서비스명:", df["개방서비스명"].dropna().astype(str).unique()[:5])
print("rows:", len(df))
print("cols:", len(df.columns))
print("head columns:", list(df.columns)[:30])
print(df.head(3).to_string(index=False))
