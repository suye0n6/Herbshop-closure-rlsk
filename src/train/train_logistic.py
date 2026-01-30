import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

df = pd.read_parquet("data/processed/train_table.parquet")

features = ["active_cnt", "net_change_12m", "trend_slope_12m", "volatility_12m"]
target = "label_close_12m"

# ---------------------------------
# 1) 비정상 초기 구간 제거 (1900 더미 방지)
# ---------------------------------
df = df[df["snapshot_month"] >= pd.Timestamp("2005-01-01")].copy()

# ---------------------------------
# 2) 시간 기준 Train / Valid split
# ---------------------------------
split_date = pd.Timestamp("2022-01-01")
train = df[df["snapshot_month"] < split_date]
valid = df[df["snapshot_month"] >= split_date]

X_train, y_train = train[features], train[target]
X_valid, y_valid = valid[features], valid[target]

# ---------------------------------
# 3) 모델 (불균형 대응)
# ---------------------------------
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        n_jobs=1
    ))
])

model.fit(X_train, y_train)

pred = model.predict_proba(X_valid)[:, 1]

roc = roc_auc_score(y_valid, pred)
pr = average_precision_score(y_valid, pred)

print("Train size:", len(train), "Valid size:", len(valid))
print("Positive rate (train):", round(y_train.mean(), 4))
print("Positive rate (valid):", round(y_valid.mean(), 4))
print("Validation ROC-AUC:", round(roc, 4))
print("Validation PR-AUC :", round(pr, 4))
