import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ================== 全局配置 ==================
SEED = 42
N_TRAIN, N_VAL, N_TEST = 5400, 1800, 1800
FEATURE_COLS = [
    'Unit Weight (kN/m³)',
    'Cohesion (kPa)',
    'Internal Friction Angle (°)',
    'Slope Angle (°)',
    'Slope Height (m)',
    'Pore Water Pressure Ratio',
    'Reinforcement Numeric',
]
TARGET_COL = 'Factor of Safety (FS)'
CSV_OUT = 'experiment1_19models_7feat_results.csv'
INFO_OUT = 'experiment1_19models_info.txt'

MODEL_NAME = 'GPR'
CATEGORY = 'Traditional ML'
MODEL_PARAMS = {
    'kernel': 'RBF()',
    'alpha': 1e-10,
}


# ================== 数据 ==================
def load_data(data_path):
    df = pd.read_csv(data_path)
    # 统一规范：删除 'split'（自建列）与 'Reinforcement Type'，保留 'Reinforcement Numeric'
    df = df.drop(columns=[c for c in ['split', 'Reinforcement Type'] if c in df.columns])
    df = df[FEATURE_COLS + [TARGET_COL]].dropna()
    print(f"完整数据集形状: {df.shape}")
    X = df[FEATURE_COLS].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(np.float64)
    return X, y


def split_dataset(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=N_VAL + N_TEST, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=N_TEST, random_state=SEED)
    assert (X_train.shape[0], X_val.shape[0], X_test.shape[0]) == (N_TRAIN, N_VAL, N_TEST)
    print(f"训练/验证/测试: {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train_pp = scaler.fit_transform(X_train)   # 仅训练集 fit
    X_val_pp = scaler.transform(X_val)
    X_test_pp = scaler.transform(X_test)
    return X_train_pp, X_val_pp, X_test_pp, scaler


# ================== 评估（审稿人 #7: RMSE 必须 = sqrt(MSE)） ==================
def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2, 'MAPE(%)': mape}


# ================== 结果写入 ==================
def append_result_row(metrics, params):
    row = {
        'Category': CATEGORY,
        'Model': MODEL_NAME,
        'MSE': round(metrics['MSE'], 6),
        'RMSE': round(metrics['RMSE'], 6),
        'MAE': round(metrics['MAE'], 6),
        'R²': round(metrics['R²'], 6),
        'MAPE(%)': round(metrics['MAPE(%)'], 6),
        'Params': params,   # 审稿人 R2#8: 复杂度量化（GPR 无显式参数，记 N/A）
    }
    df = pd.DataFrame([row])
    if os.path.exists(CSV_OUT):
        old = pd.read_csv(CSV_OUT)
        # 同模型重跑时覆盖旧行，避免重复累积
        df = pd.concat([old[old['Model'] != MODEL_NAME], df], ignore_index=True)
    df.to_csv(CSV_OUT, index=False)
    print(f"\n结果已写入 {CSV_OUT}")


def append_info():
    from sklearn import __version__ as sk_version
    lines = [
        "=" * 60,
        f"模型: {MODEL_NAME} (Category: {CATEGORY})",
        f"特征数: 7（删除 'split' 与 'Reinforcement Type'）; 划分: {N_TRAIN}/{N_VAL}/{N_TEST}; SEED={SEED}",
        f"预处理: StandardScaler(仅训练集 fit)",
        f"模型超参: {MODEL_PARAMS}（固定超参，未做调优）",
        f"Params 说明: GPR 无显式可计参数（核超参数由优化自动学习），记 N/A",
        f"随机性说明: GPR 为确定性模型（无 random_state 参数，n_restarts_optimizer=0），单次运行",
        f"软件版本: sklearn={sk_version}, numpy={np.__version__}, pandas={pd.__version__}",
        "=" * 60,
    ]
    with open(INFO_OUT, 'a', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


# ================== 主流程 ==================
def main():
    print("\n" + "=" * 70)
    print(f" Experiment I - {MODEL_NAME} (7 特征)")
    print("=" * 70)

    data_path = 'processed_slope_stability_dataset.csv'
    if not os.path.exists(data_path):
        print(f"错误: 数据文件 {data_path} 不存在")
        return

    X, y = load_data(data_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    X_train_pp, X_val_pp, X_test_pp, _ = preprocess(X_train, X_val, X_test)

    # 训练（固定超参，全量 5400 样本，GPR 无随机性）
    print(f"\n训练 GaussianProcessRegressor(kernel={MODEL_PARAMS['kernel']}, alpha={MODEL_PARAMS['alpha']}) ...")
    print("警告: GPR 训练复杂度 O(n^3)，全量 5400 样本耗时可能较长，请耐心等待...")
    model = GaussianProcessRegressor(kernel=RBF(), alpha=MODEL_PARAMS['alpha'])
    model.fit(X_train_pp, y_train)
    print("训练完成。")

    # Params: GPR 无显式可计参数
    params = 'N/A'

    # 评估
    y_pred = model.predict(X_test_pp)
    metrics = compute_metrics(y_test, y_pred)

    # 控制台输出
    print("\n===== 测试集评估结果 =====")
    print(f"  MSE  : {metrics['MSE']:.6f}")
    print(f"  RMSE : {metrics['RMSE']:.6f}   (= sqrt(MSE) = {np.sqrt(metrics['MSE']):.6f})")
    print(f"  MAE  : {metrics['MAE']:.6f}")
    print(f"  R²   : {metrics['R²']:.4f}")
    print(f"  MAPE : {metrics['MAPE(%)']:.2f}%")
    print(f"  Params: {params}")

    append_result_row(metrics, params)
    append_info()

    print(f"\n===== {MODEL_NAME} 完成 =====")


if __name__ == "__main__":
    main()