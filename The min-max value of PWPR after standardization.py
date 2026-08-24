#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""报告标准化后 Pore Water Pressure Ratio 的 min/max（验证 -1 哨兵在观测范围内）"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    'Unit Weight (kN/m³)', 'Cohesion (kPa)', 'Internal Friction Angle (°)',
    'Slope Angle (°)', 'Slope Height (m)', 'Pore Water Pressure Ratio',
    'Reinforcement Numeric',
]

df = pd.read_csv('slope_stability_dataset.csv')
df = df.drop(columns=[c for c in ['split', 'Reinforcement Type'] if c in df.columns])
df = df[FEATURE_COLS + ['Factor of Safety (FS)']].dropna()
print('数据形状:', df.shape)

scaler_path = 'utso_7feat/scaler.joblib'
if os.path.exists(scaler_path):
    scaler = joblib.load(scaler_path)
    print('使用 utso_7feat/scaler.joblib（5,400 训练集拟合）')
else:
    print('未找到 scaler，改用前 5,400 行拟合（与训练协议一致）')
    scaler = StandardScaler()
    scaler.fit(df[FEATURE_COLS].iloc[:5400].values)

Xstd = scaler.transform(df[FEATURE_COLS].values.astype(np.float64))
pore_idx = FEATURE_COLS.index('Pore Water Pressure Ratio')
col = Xstd[:, pore_idx]
print(f'\n标准化后 PWPR: min={col.min():.4f}, max={col.max():.4f}, mean={col.mean():.4f}, std={col.std():.4f}')
print(f'哨兵 -1 是否在 [min, max] 范围内: {col.min() <= -1 <= col.max()}')