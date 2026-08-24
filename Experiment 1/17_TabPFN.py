import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ================== 全局配置 ==================
SEED = 42
N_TRAIN, N_VAL, N_TEST = 5400, 1800, 1800
N_RUNS = 3
RUN_SEEDS = [42, 142, 242]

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

MODEL_NAME = 'TabPFN'
CATEGORY = 'Tabular-specific'

# ⚠️ 修改为你的 tabpfn checkpoint 实际路径
TABPFN_CKPT_PATH = r'C:\Users\98178\AppData\Roaming\tabpfn\tabpfn-v2.5-regressor-v2.5_default.ckpt'

# 统一模型参数（与 II-A 完全一致）
TABPFN_PARAMS = {
    'epochs': 100,
    'learning_rate': 6e-7,
    'weight_decay': 0.1,
    'early_stopping': True,
    'early_stopping_patience': 10,
    'validation_split_ratio': 0.15,
    'n_estimators_finetune': 5,
    'n_estimators_validation': 2,
    'n_estimators_final_inference': 16,
    'mse_loss_weight': 10,
    'crps_loss_weight': 1.0,
    'use_activation_checkpointing': True,
    'grad_clip_value': 1.0,
    'extra_regressor_kwargs': {'model_path': TABPFN_CKPT_PATH},
}

# 尝试导入 TabPFN
_TABPFN_AVAILABLE = False
_TABPFN_IMPORT_ERROR = None
try:
    import torch
    from tabpfn.finetuning import FinetunedTabPFNRegressor
    _TABPFN_AVAILABLE = True
except ImportError as e:
    _TABPFN_IMPORT_ERROR = str(e)


# ================== 数据 ==================
def load_data(data_path):
    df = pd.read_csv(data_path)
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
    X_train_pp = scaler.fit_transform(X_train).astype(np.float32)
    X_val_pp = scaler.transform(X_val).astype(np.float32)
    X_test_pp = scaler.transform(X_test).astype(np.float32)
    return X_train_pp, X_val_pp, X_test_pp, scaler


def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2, 'MAPE(%)': mape}


def append_skip_row():
    """TabPFN 不可用时写入占位行"""
    row = {
        'Category': CATEGORY,
        'Model': MODEL_NAME,
        'MSE': 'N/A',
        'RMSE': 'N/A',
        'MAE': 'N/A',
        'R²': 'N/A',
        'MAPE(%)': 'N/A',
        'Params': 'N/A',
    }
    df = pd.DataFrame([row])
    if os.path.exists(CSV_OUT):
        old = pd.read_csv(CSV_OUT)
        df = pd.concat([old[old['Model'] != MODEL_NAME], df], ignore_index=True)
    df.to_csv(CSV_OUT, index=False)
    print(f"\n>>> {MODEL_NAME} 已跳过, 写入 N/A <<<")


def append_result_row(metrics, params, r2_std=None):
    row = {
        'Category': CATEGORY,
        'Model': MODEL_NAME,
        'MSE': round(metrics['MSE'], 6),
        'RMSE': round(metrics['RMSE'], 6),
        'MAE': round(metrics['MAE'], 6),
        'R²': round(metrics['R²'], 6),
        'MAPE(%)': round(metrics['MAPE(%)'], 6),
        'Params': params,
    }
    if r2_std is not None:
        row['R²_std'] = round(r2_std, 6)
    df = pd.DataFrame([row])
    if os.path.exists(CSV_OUT):
        old = pd.read_csv(CSV_OUT)
        df = pd.concat([old[old['Model'] != MODEL_NAME], df], ignore_index=True)
    df.to_csv(CSV_OUT, index=False)
    print(f"\n结果已写入 {CSV_OUT}")


def append_info(skipped=False):
    from sklearn import __version__ as sk_version
    lines = ["=" * 60]
    if skipped:
        lines += [
            f"模型: {MODEL_NAME} (Category: {CATEGORY}) - **已跳过**",
            f"原因: TabPFN 导入失败: {_TABPFN_IMPORT_ERROR}",
            f"替代方案: 请 'pip install tabpfn==2.5' 后重试",
            "=" * 60,
        ]
    else:
        lines += [
            f"模型: {MODEL_NAME} (Category: {CATEGORY})",
            f"特征数: 7（删除 'split' 与 'Reinforcement Type'）; 划分: {N_TRAIN}/{N_VAL}/{N_TEST}; SEED={SEED}",
            f"预处理: StandardScaler(仅训练集 fit)",
            f"模型: FinetunedTabPFNRegressor (tabpfn 2.5), epochs={TABPFN_PARAMS['epochs']}",
            f"随机性处理: {N_RUNS} 次独立运行, seed={RUN_SEEDS}; R² 列报告均值±std",
            f"软件版本: sklearn={sk_version}, tabpfn 2.5, numpy={np.__version__}",
            "=" * 60,
        ]
    with open(INFO_OUT, 'a', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def single_run(X_train_pp, y_train, X_test_pp, y_test, run_seed):
    """单次训练+评估（完整数据，无缺失）"""
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 构建模型参数，覆盖 random_state
    params = dict(TABPFN_PARAMS)
    params['random_state'] = run_seed
    params['device'] = device
    # 确保 checkpoint 路径
    if 'extra_regressor_kwargs' not in params:
        params['extra_regressor_kwargs'] = {}
    params['extra_regressor_kwargs']['model_path'] = TABPFN_CKPT_PATH

    model = FinetunedTabPFNRegressor(**params)
    model.fit(X_train_pp, y_train)

    y_pred = model.predict(X_test_pp)
    metrics = compute_metrics(y_test, y_pred)

    # Params: 尝试从底层 PyTorch 模型获取参数总数
    try:
        if hasattr(model, 'model_'):
            params_count = int(sum(p.numel() for p in model.model_.parameters()))
        elif hasattr(model, 'model'):
            params_count = int(sum(p.numel() for p in model.model.parameters()))
        else:
            params_count = 'N/A'
    except Exception:
        params_count = 'N/A'

    return metrics, params_count


def main():
    print("\n" + "=" * 70)
    print(f" Experiment I - {MODEL_NAME} (7 特征, {N_RUNS} 次独立运行)")
    print("=" * 70)

    if not _TABPFN_AVAILABLE:
        print(f">>> 跳过: TabPFN 导入失败 ({_TABPFN_IMPORT_ERROR}) <<<")
        print(f">>> 请 'pip install tabpfn==2.5' 后重试 <<<")
        append_skip_row()
        append_info(skipped=True)
        return

    if not os.path.exists(TABPFN_CKPT_PATH):
        print(f">>> 警告: TabPFN checkpoint 未找到 ({TABPFN_CKPT_PATH}) <<<")
        print(f">>> 请修改 TABPFN_CKPT_PATH 为正确路径后重试 <<<")

    data_path = 'processed_slope_stability_dataset.csv'
    if not os.path.exists(data_path):
        print(f"错误: 数据文件 {data_path} 不存在")
        return

    X, y = load_data(data_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    X_train_pp, X_val_pp, X_test_pp, _ = preprocess(X_train, X_val, X_test)

    all_metrics = []
    params = None

    for i, run_seed in enumerate(RUN_SEEDS, 1):
        print(f"\n--- 第 {i}/{N_RUNS} 次运行 (random_state={run_seed}) ---")
        m, p = single_run(X_train_pp, y_train, X_test_pp, y_test, run_seed)
        all_metrics.append(m)
        if params is None:
            params = p
        print(f"  R² = {m['R²']:.4f}, MSE = {m['MSE']:.6f}, MAPE = {m['MAPE(%)']:.2f}%")

    avg = {}
    for key in ['MSE', 'RMSE', 'MAE', 'R²', 'MAPE(%)']:
        vals = [m[key] for m in all_metrics]
        avg[key] = float(np.mean(vals))
    r2_vals = [m['R²'] for m in all_metrics]
    r2_std = float(np.std(r2_vals, ddof=1))

    print("\n===== 测试集评估结果 (3 次运行均值) =====")
    print(f"  MSE  : {avg['MSE']:.6f} ± {np.std([m['MSE'] for m in all_metrics], ddof=1):.6f}")
    print(f"  RMSE : {avg['RMSE']:.6f}")
    print(f"  MAE  : {avg['MAE']:.6f} ± {np.std([m['MAE'] for m in all_metrics], ddof=1):.6f}")
    print(f"  R²   : {avg['R²']:.4f} ± {r2_std:.4f}")
    print(f"  MAPE : {avg['MAPE(%)']:.2f}% ± {np.std([m['MAPE(%)'] for m in all_metrics], ddof=1):.2f}%")
    print(f"  Params (总可学习参数): {params}")

    append_result_row(avg, params, r2_std)
    append_info(skipped=False)

    print(f"\n===== {MODEL_NAME} 完成 =====")


if __name__ == "__main__":
    main()