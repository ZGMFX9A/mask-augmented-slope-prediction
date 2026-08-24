import numpy as np, pandas as pd, joblib, os, json, tempfile
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

SEED = 42
FEATURE_COLS = ['Unit Weight (kN/m³)','Cohesion (kPa)','Internal Friction Angle (°)',
                'Slope Angle (°)','Slope Height (m)','Pore Water Pressure Ratio',
                'Reinforcement Numeric']
TARGET = 'Factor of Safety (FS)'
PORE_RAW_IDX = 5

UTSO_DIR = 'utso_7feat'
CSV_PATH = 'processed_slope_stability_dataset.csv'   # 9,000 行开发集
# 若你的文件名不同，改这里即可
MODELS = {
    'RF':  ('optimized_rf_model.joblib', 'selected_indices_rf.npy'),
    'GB':  ('optimized_gb_model.joblib', 'selected_indices_gb.npy'),
    'XGB': ('optimized_xgb_model.joblib','selected_indices_xgb.npy'),
    'LGB': ('optimized_lgb_model.joblib','selected_indices_lgb.npy'),
    'CB':  ('optimized_cb_model.joblib', 'selected_indices_cb.npy'),
}

# ---------- 数据：与 II-A/UTSO 相同的 5400/1800/1800 划分 ----------
df = pd.read_csv(CSV_PATH)
df = df.drop(columns=[c for c in ['split','Reinforcement Type'] if c in df.columns])
X = df[FEATURE_COLS].values.astype(np.float64)
y = df[TARGET].values.astype(np.float64)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=3600, random_state=SEED)
_, X_test, _, y_test = train_test_split(X_temp, y_temp, test_size=1800, random_state=SEED)
scaler = StandardScaler().fit(X_train)
X_test_pp = scaler.transform(X_test)
X_test_miss = X_test_pp.copy()
X_test_miss[:, PORE_RAW_IDX] = -1.0

print(f"{'Model':<5}{'PWPR':>7}{'total':>8}{'PWPR%':>8}{'R2 clean':>10}{'R2 100%':>10}{'dR2':>9}")
for name, (mfile, ifile) in MODELS.items():
    model = joblib.load(os.path.join(UTSO_DIR, mfile))
    sel = np.load(os.path.join(UTSO_DIR, ifile)).tolist()
    pore_local = sel.index(PORE_RAW_IDX)
    Xs = X_test_pp[:, sel]; Xm = X_test_miss[:, sel]
    r2c = r2_score(y_test, model.predict(Xs))
    r2m = r2_score(y_test, model.predict(Xm))

    pwpr, total = 0, 0
    if name in ('RF', 'GB'):
        ests = model.estimators_
        if name == 'GB':
            ests = ests.ravel()
        for t in ests:
            f = t.tree_.feature
            pwpr += int((f == pore_local).sum())
            total += int((f >= 0).sum())
    elif name == 'XGB':
        dt = model.get_booster().trees_to_dataframe()
        sp = dt[dt['Feature'] != 'Leaf']
        total = len(sp)
        pwpr = int((sp['Feature'] == f'f{pore_local}').sum())
    elif name == 'LGB':
        dt = model.booster_.trees_to_dataframe()
        sp = dt[dt['split_feature'].notna()]
        total = len(sp)
        names = sp['split_feature'].astype(str)
        pwpr = int((names == f'Column_{pore_local}').sum())
    elif name == 'CB':
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            model.save_model(f.name, format='json'); pth = f.name
        with open(pth) as f:
            mj = json.load(f)
        os.unlink(pth)
        for tree in mj['oblivious_trees']:
            for s in tree['splits']:
                total += 1
                fi = s['float_feature_index']
                if fi == pore_local or fi == PORE_RAW_IDX:
                    pwpr += 1
    print(f"{name:<5}{pwpr:>7}{total:>8}{pwpr/max(total,1)*100:>7.1f}%{r2c:>10.4f}{r2m:>10.4f}{r2c-r2m:>+9.4f}")