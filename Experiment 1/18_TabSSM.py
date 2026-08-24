import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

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

MODEL_NAME = 'TabSSM'
CATEGORY = 'Tabular-specific'

BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
PATIENCE = 10
D_MODEL = 64
D_STATE = 16
N_LAYERS = 2

# SSM 实现检测（严格保留原版逻辑）
_MAMBA_AVAILABLE = False
_SSM_IMPL = None
try:
    from mamba_ssm import Mamba
    _MAMBA_AVAILABLE = True
    _SSM_IMPL = "mamba"
    print("✓ mamba-ssm 已导入")
except ImportError:
    _SSM_IMPL = "simple"
    print("⚠ mamba-ssm 不可用，使用 SimpleSSM (LSTM) 备选")


# ================== 网络（严格保留原版架构） ==================
class SimpleSSM(nn.Module):
    """备选 SSM：单层 LSTM（原版设计）"""
    def __init__(self, d_model):
        super().__init__()
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
    def forward(self, x):
        out, _ = self.lstm(x)
        return out


class TabSSMRegressor(nn.Module):
    def __init__(self, seq_len, d_model=64, n_layers=2, d_state=16):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)       # 每个特征值单独投影
        self.ssm_layers = nn.ModuleList()
        if _SSM_IMPL == "mamba":
            for _ in range(n_layers):
                self.ssm_layers.append(
                    Mamba(d_model=d_model, d_state=d_state, d_conv=4, expand_factor=2))
        else:
            for _ in range(n_layers):
                self.ssm_layers.append(SimpleSSM(d_model))
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq_len, 1) — 原版 reshape_for_ssm 保证此形状
        x = self.input_proj(x)                     # (batch, seq_len, d_model)
        for layer in self.ssm_layers:
            x = layer(x)
        x = self.norm(x)
        x = x.transpose(1, 2)                     # (batch, d_model, seq_len)
        x = self.pool(x).squeeze(-1)               # (batch, d_model)
        return self.fc(x).squeeze(-1)              # (batch,)


# ================== 数据 ==================
def load_data(data_path):
    df = pd.read_csv(data_path)
    df = df.drop(columns=[c for c in ['split', 'Reinforcement Type'] if c in df.columns])
    df = df[FEATURE_COLS + [TARGET_COL]].dropna()
    print(f"完整数据集形状: {df.shape}")
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)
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


def reshape_for_ssm(X):
    """原版 reshape：(batch, features) → (batch, seq_len, 1)"""
    return X.reshape(-1, X.shape[1], 1)


class SlopeStabilityDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2, 'MAPE(%)': mape}


def append_result_row(metrics, params, r2_std=None):
    row = {
        'Category': CATEGORY, 'Model': MODEL_NAME,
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


def append_info():
    from sklearn import __version__ as sk_version
    params = count_params()
    ssm_type = 'mamba-ssm' if _MAMBA_AVAILABLE else 'SimpleSSM (LSTM)'
    lines = [
        "=" * 60,
        f"模型: {MODEL_NAME} (Category: {CATEGORY})",
        f"特征数: 7（删除 'split' 与 'Reinforcement Type'）; 划分: {N_TRAIN}/{N_VAL}/{N_TEST}; SEED={SEED}",
        f"预处理: StandardScaler(仅训练集 fit)",
        f"架构: input_proj(1→{D_MODEL}) + {N_LAYERS}×{ssm_type}(d_model={D_MODEL}, d_state={D_STATE}) + LayerNorm + AvgPool + FC({D_MODEL},1)",
        f"输入: reshape → (batch, seq_len=7, 1), 7 个 token 各自投影",
        f"训练超参: lr={LR}, adam, MSE, epochs={EPOCHS}, batch_size={BATCH_SIZE}, patience={PATIENCE}",
        f"随机性处理: {N_RUNS} 次独立运行, seed={RUN_SEEDS}; R² 列报告均值±std",
        f"Params: {params}",
        f"软件版本: sklearn={sk_version}, torch={torch.__version__}, numpy={np.__version__}",
        "=" * 60,
    ]
    with open(INFO_OUT, 'a', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def count_params():
    model = TabSSMRegressor(seq_len=7, d_model=D_MODEL, n_layers=N_LAYERS, d_state=D_STATE)
    return int(sum(p.numel() for p in model.parameters()))


def set_all_seeds(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def single_run(X_train_pp, y_train, X_test_pp, y_test, run_seed):
    """单次训练+评估（严格保留原版训练流程）"""
    set_all_seeds(run_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # reshape → (batch, seq_len, 1)
    X_tr_r = reshape_for_ssm(X_train_pp)
    X_te_r = reshape_for_ssm(X_test_pp)

    # 从训练集中分出 val（10%）
    n_val = int(0.1 * len(X_tr_r))
    X_tr2, X_val2 = X_tr_r[:-n_val], X_tr_r[-n_val:]
    y_tr2, y_val2 = y_train[:-n_val], y_train[-n_val:]

    train_dataset = SlopeStabilityDataset(X_tr2, y_tr2)
    val_dataset = SlopeStabilityDataset(X_val2, y_val2)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    seq_len = X_train_pp.shape[1]                                    # 7
    model = TabSSMRegressor(seq_len=seq_len, d_model=D_MODEL,
                            n_layers=N_LAYERS, d_state=D_STATE).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_loss += criterion(model(bx), by).item() * bx.size(0)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        X_te_t = torch.tensor(X_te_r, dtype=torch.float32).to(device)
        y_pred = model(X_te_t).cpu().numpy().flatten()

    metrics = compute_metrics(y_test, y_pred)
    params = int(sum(p.numel() for p in model.parameters()))
    return metrics, params


def main():
    print("\n" + "=" * 70)
    print(f" Experiment I - {MODEL_NAME} (7 特征, {N_RUNS} 次独立运行)")
    print(f" 设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f" SSM: {_SSM_IMPL}")
    print("=" * 70)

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
        print(f"\n--- 第 {i}/{N_RUNS} 次运行 (seed={run_seed}) ---")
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
    append_info()

    print(f"\n===== {MODEL_NAME} 完成 =====")


if __name__ == "__main__":
    main()