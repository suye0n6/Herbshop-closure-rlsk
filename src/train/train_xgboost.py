import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

df = pd.read_parquet("data/processed/train_table.parquet")

target = "label_close_12m"
features = [c for c in df.columns if c not in [target, "snapshot_month"]]

# 누수 의심 피처 제거 (A/B 테스트)
leak_prefixes = ("update_recency_days", "update_flag_")
features = [c for c in features if not c.startswith(leak_prefixes)]

# 1900 더미 구간 제거
df = df[df["snapshot_month"] >= pd.Timestamp("2005-01-01")].copy()

split_date = pd.Timestamp("2022-01-01")
train = df[df["snapshot_month"] < split_date]
valid = df[df["snapshot_month"] >= split_date]

X_train, y_train = train[features], train[target]
X_valid, y_valid = valid[features], valid[target]

pos = y_train.sum()
neg = len(y_train) - pos
scale_pos_weight = (neg / pos) if pos > 0 else 1.0

model = XGBClassifier(
    n_estimators=800,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="aucpr",
    scale_pos_weight=scale_pos_weight,
    n_jobs=4,
    random_state=42,
)

model.fit(X_train, y_train)

pred = model.predict_proba(X_valid)[:, 1]

roc = roc_auc_score(y_valid, pred)
pr = average_precision_score(y_valid, pred)

print("num_features:", len(features))
print("Validation ROC-AUC:", round(roc, 4))
print("Validation PR-AUC :", round(pr, 4))

# Top-k precision
for k in [1, 2, 5, 10]:
    thr = np.quantile(pred, 1 - k/100)
    picked = pred >= thr
    precision = y_valid[picked].mean()
    print(f"Top {k}% precision:", round(float(precision), 4), "(n=", int(picked.sum()), ")")

# 중요 피처 상위 10개
importances = model.feature_importances_
order = np.argsort(importances)[::-1][:10]
print("\nTop 10 feature importances:")
for i in order:
    print(features[i], round(float(importances[i]), 4))
