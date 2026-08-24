#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R2-10 阈值扫描（PC 端）：RF Before（深度截断版，与固件逻辑一致）在部署集上的告警阈值扫描
阈值 1.0 应复现 Table 12 的 RF-Before (13/9/970/8)；
随后扫描 1.1 / 1.2，核实正文"0.619→0.667/1.000、误报 9→12/28"。
输入：
  randomforest_maskaug_7feat/randomforest_maskaug_model.joblib + randomforest_scaler.joblib
  deployment_validation_1000.csv（= 烧录进 LittleFS 的 data-1.csv，7 特征 + FS，PWPR=-1）
"""
import numpy as np, pandas as pd, joblib

FEATURE_COLS = ['Unit Weight (kN/m³)','Cohesion (kPa)','Internal Friction Angle (°)',
                'Slope Angle (°)','Slope Height (m)','Pore Water Pressure Ratio',
                'Reinforcement Numeric']
TARGET = 'Factor of Safety (FS)'
MAX_DEPTH = 6
MODEL_PATH  = 'randomforest_maskaug_7feat/randomforest_maskaug_model.joblib'
SCALER_PATH = 'randomforest_maskaug_7feat/randomforest_scaler.joblib'
CSV_PATH    = 'deployment_validation_1000.csv'

def collect_tree(est, max_depth):
    t = est.tree_
    left, right = t.children_left, t.children_right
    depth = np.full(t.node_count, -1, dtype=np.int32)
    depth[0] = 0
    q = [0]; h = 0
    while h < len(q):
        u = q[h]; h += 1
        if left[u] != right[u] and depth[u] < max_depth:
            for c in (left[u], right[u]):
                if depth[c] == -1:
                    depth[c] = depth[u] + 1
                    q.append(c)
    return t, depth

def tree_predict(t, depth, x, max_depth):
    n = 0
    while True:
        if t.children_left[n] == t.children_right[n] or depth[n] >= max_depth:
            return t.value[n][0][0]
        n = t.children_left[n] if x[t.feature[n]] < t.threshold[n] else t.children_right[n]

def predict_truncated(model, X, max_depth=MAX_DEPTH):
    trees = [collect_tree(e, max_depth) for e in model.estimators_]
    out = np.zeros(len(X))
    for (t, depth) in trees:
        for i, x in enumerate(X):
            out[i] += tree_predict(t, depth, x, max_depth)
    return out / len(trees)

df = pd.read_csv(CSV_PATH)
X_raw = df[FEATURE_COLS].values.astype(np.float64)
y = df[TARGET].values.astype(np.float64)
scaler = joblib.load(SCALER_PATH)

X_std = np.empty_like(X_raw)
for j in range(X_raw.shape[1]):
    col = X_raw[:, j]
    X_std[:, j] = np.where(col == -1.0, -1.0, (col - scaler.mean_[j]) / scaler.scale_[j])

model = joblib.load(MODEL_PATH)
pred = predict_truncated(model, X_std)

print(f"{'thr':>6}{'TP':>5}{'FP':>5}{'TN':>5}{'FN':>5}{'recall':>9}{'prec':>9}{'F1':>8}{'FNR':>8}")
for thr in [1.0, 1.1, 1.2]:
    warn = pred < thr
    un = y < 1.0
    tp = int((warn & un).sum()); fp = int((warn & ~un).sum())
    tn = int((~warn & ~un).sum()); fn = int((~warn & un).sum())
    rec = tp/(tp+fn) if (tp+fn) else 0.0
    prec = tp/(tp+fp) if (tp+fp) else 0.0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    fnr = fn/(tp+fn) if (tp+fn) else 0.0
    print(f"{thr:>6.1f}{tp:>5}{fp:>5}{tn:>5}{fn:>5}{rec:>9.4f}{prec:>9.4f}{f1:>8.4f}{fnr:>8.4f}")