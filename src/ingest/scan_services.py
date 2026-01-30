from pathlib import Path
import pandas as pd

base = Path("data/raw/6110000")
csvs = sorted(base.glob("**/*.csv"))

def read_csv_any(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949", low_memory=False)

seen = {}  # service_name -> example file

for p in csvs:
    try:
        # 컬럼만 빠르게 보려고 nrows=200 정도만 읽어도 충분
        df = read_csv_any(p).head(200)
    except Exception:
        continue

    if "개방서비스명" not in df.columns:
        continue

    vals = df["개방서비스명"].dropna().astype(str).unique().tolist()
    for v in vals:
        if v not in seen:
            seen[v] = str(p)

for k in sorted(seen.keys()):
    print(f"{k}\t{seen[k]}")
