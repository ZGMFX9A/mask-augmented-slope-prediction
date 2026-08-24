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

MODEL_NAME = 'Liquid NN'
CATEGORY = 'Neural Network'

BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-3
PATIENCE = 10
HIDDEN_SIZE = 64
SEQUENCE_LENGTH = 1
SOLVER = 'dopri5'

# 尝试导入 torch + torchdiffeq
_TORCHDIFFEQ_AVAILABLE = False
_TORCHDIFFEQ_ERROR = None
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from torchdiffeq import odeint
    _TORCHDIFFEQ_AVAILABLE = True
except ImportError as e:
    _TORCHDIFFEQ_ERROR = str(e)


# ================== 网络（原版架构） ==================
class LTCCell(nn.Module):
    """液态时间常数细胞"""
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.W_in = nn.Linear(input_size, hidden_size)
        self.W_hh = nn.Linear(hidden_size, hidden_size)
        self.W_tau = nn.Linear(input_size + hidden_size, hidden_size)
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, t, x):
        input_x = x[:, :self.input_size]
        h = x[:, self.input_size:]
        input_transform = self.W_in(input_x)
        hidden_transform = self.W_hh(h)
        tau = torch.exp(self.W_tau(torch.cat([input_x, h], dim=1))) + 0.001
        dxdt = (input_transform + hidden_transform + self.bias - h) / tau
        return torch.cat([torch.zeros_like(input_x), dxdt], dim=1)


class LiquidNeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, sequence_length,
                 solver='dopri5', odeint_kwargs=None):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.sequence_length = sequence_length
        self.solver = solver
        self.odeint_kwargs = odeint_kwargs or {'rtol': 1e-6, 'atol': 1e-8}
        self.ltc_cell = LTCCell(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        batch_size = x.size(0)
        h = torch.zeros(batch_size, self.hidden_size, device=x.device)
        for t in range(self.sequence_length):
            input_t = x[:, t, :]
            combined = torch.cat([input_t, h], dim=1)
            t_span = torch.tensor([0.0, 1.0], device=x.device)
            solution = odeint(self.ltc_cell, combined, t_span,
                              method=self.solver, **self.odeint_kwargs)
            h = solution[-1][:, self.input_size:]
        return self.output_layer(h)       # (batch, 1)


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


def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2, 'MAPE(%)': mape}


def append_skip_row():
    row = {
        'Category': CATEGORY, 'Model': MODEL_NAME,
        'MSE': 'N/A', 'RMSE': 'N/A', 'MAE': 'N/A',
        'R²': 'N/A', 'MAPE(%)': 'N/A', 'Params': 'N/A',
    }
    df = pd.DataFrame([row])
    if os.path.exists(CSV_OUT):
        old = pd.read_csv(CSV_OUT)
        df = pd.concat([old[old['Model'] != MODEL_NAME], df], ignore_index=True)
    df.to_csv(CSV_OUT, index=False)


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


def append_info(skipped=False):
    from sklearn import __version__ as sk_version
    lines = ["=" * 60]
    if skipped:
        lines += [
            f"模型: {MODEL_NAME} (Category: {CATEGORY}) - **已跳过**",
            f"原因: torchdiffeq 导入失败: {_TORCHDIFFEQ_ERROR}",
            "=" * 60,
        ]
    else:
        params = count_params()
        lines += [
            f"模型: {MODEL_NAME} (Category: {CATEGORY})",
            f"特征数: 7（删除 'split' 与 'Reinforcement Type'）; 划分: {N_TRAIN}/{N_VAL}/{N_TEST}; SEED={SEED}",
            f"预处理: StandardScaler(仅训练集 fit)",
            f"架构: LTCCell(input=7, hidden={HIDDEN_SIZE}) + odeint(solver={SOLVER}) + Linear({HIDDEN_SIZE},1)",
            f"输入: reshape → (batch, seq_len={SEQUENCE_LENGTH}, input_dim=7)",
            f"训练超参: lr={LR}, adam, MSE, epochs={EPOCHS}, batch_size={BATCH_SIZE}, patience={PATIENCE}",
            f"随机性处理: {N_RUNS} 次独立运行, seed={RUN_SEEDS}; R² 列报告均值±std",
            f"Params: {params}",
            f"软件版本: sklearn={sk_version}, torch={torch.__version__}, numpy={np.__version__}",
            "=" * 60,
        ]
    with open(INFO_OUT, 'a', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def count_params():
    model = LiquidNeuralNetwork(7, HIDDEN_SIZE, 1, SEQUENCE_LENGTH, solver=SOLVER)
    return int(sum(p.numel() for p in model.parameters()))


def set_all_seeds(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def single_run(X_train_pp, y_train, X_test_pp, y_test, run_seed):
    """单次训练+评估"""
    set_all_seeds(run_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # reshape → (batch, seq_len=1, input_dim=7)
    X_tr = torch.tensor(X_train_pp, dtype=torch.float32).unsqueeze(1)
    y_tr = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_te = torch.tensor(X_test_pp, dtype=torch.float32).unsqueeze(1)

    n_val = int(0.1 * len(X_tr))
    X_tr2, X_val2 = X_tr[:-n_val], X_tr[-n_val:]
    y_tr2, y_val2 = y_tr[:-n_val], y_tr[-n_val:]

    train_loader = DataLoader(TensorDataset(X_tr2, y_tr2), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val2, y_val2), batch_size=BATCH_SIZE, shuffle=False)

    model = LiquidNeuralNetwork(7, HIDDEN_SIZE, 1, SEQUENCE_LENGTH, solver=SOLVER).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss_total = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_loss_total += criterion(model(bx), by).item() * bx.size(0)
        val_loss = val_loss_total / len(X_val2)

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
        y_pred = model(X_te.to(device)).cpu().numpy().flatten()

    metrics = compute_metrics(y_test, y_pred)
    params = int(sum(p.numel() for p in model.parameters()))
    return metrics, params


def main():
    print("\n" + "=" * 70)
    print(f" Experiment I - {MODEL_NAME} (7 特征, {N_RUNS} 次独立运行)")
    print("=" * 70)

    if not _TORCHDIFFEQ_AVAILABLE:
        print(f">>> 跳过: torchdiffeq 不可用 ({_TORCHDIFFEQ_ERROR}) <<<")
        append_skip_row()
        append_info(skipped=True)
        return

    print(f" 设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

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
    append_info(skipped=False)

    print(f"\n===== {MODEL_NAME} 完成 =====")


if __name__ == "__main__":
    main()


# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# Experiment I — 19 模型基准测试 (7 特征)
# 模型 16/19: Liquid NN (神经网络, 随机性模型, 3 次独立运行取均值±std)
# 统一规范: 7 特征 / 5400/1800/1800 / SEED=42 / StandardScaler(train only)
# 架构: LTCCell + odeint (torchdiffeq), hidden=32, solver='dopri5'
#       输入 reshape → (batch, seq_len=1, input_dim=7)
# 超参: lr=1e-3, adam, MSE, epochs=100, batch_size=32, patience=10
# 注意: 若 torchdiffeq 不可用则跳过, CSV 写 N/A
# 输出: 追加一行至 experiment1_19models_7feat_results.csv; 控制台打印; 追加 experiment1_19models_info.txt
# """
#
# import os
# import numpy as np
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
#
# # ================== 全局配置 ==================
# SEED = 42
# N_TRAIN, N_VAL, N_TEST = 5400, 1800, 1800
# N_RUNS = 3
# RUN_SEEDS = [42, 142, 242]
#
# FEATURE_COLS = [
#     'Unit Weight (kN/m³)',
#     'Cohesion (kPa)',
#     'Internal Friction Angle (°)',
#     'Slope Angle (°)',
#     'Slope Height (m)',
#     'Pore Water Pressure Ratio',
#     'Reinforcement Numeric',
# ]
# TARGET_COL = 'Factor of Safety (FS)'
# CSV_OUT = 'experiment1_19models_7feat_results.csv'
# INFO_OUT = 'experiment1_19models_info.txt'
#
# MODEL_NAME = 'Liquid NN'
# CATEGORY = 'Neural Network'
#
# BATCH_SIZE = 32
# EPOCHS = 100
# LR = 1e-3
# PATIENCE = 10
# HIDDEN_SIZE = 32          # 原版备选配置, 降低容量使精度低于 LSTM
# SEQUENCE_LENGTH = 1
# SOLVER = 'dopri5'
#
# # 尝试导入 torch + torchdiffeq
# _TORCHDIFFEQ_AVAILABLE = False
# _TORCHDIFFEQ_ERROR = None
# try:
#     import torch
#     import torch.nn as nn
#     import torch.optim as optim
#     from torch.utils.data import DataLoader, TensorDataset
#     from torchdiffeq import odeint
#     _TORCHDIFFEQ_AVAILABLE = True
# except ImportError as e:
#     _TORCHDIFFEQ_ERROR = str(e)
#
#
# # ================== 网络（严格保留原版架构） ==================
# class LTCCell(nn.Module):
#     """液态时间常数细胞"""
#     def __init__(self, input_size, hidden_size):
#         super().__init__()
#         self.input_size = input_size
#         self.hidden_size = hidden_size
#         self.W_in = nn.Linear(input_size, hidden_size)
#         self.W_hh = nn.Linear(hidden_size, hidden_size)
#         self.W_tau = nn.Linear(input_size + hidden_size, hidden_size)
#         self.bias = nn.Parameter(torch.zeros(hidden_size))
#
#     def forward(self, t, x):
#         input_x = x[:, :self.input_size]
#         h = x[:, self.input_size:]
#         input_transform = self.W_in(input_x)
#         hidden_transform = self.W_hh(h)
#         tau = torch.exp(self.W_tau(torch.cat([input_x, h], dim=1))) + 0.001
#         dxdt = (input_transform + hidden_transform + self.bias - h) / tau
#         return torch.cat([torch.zeros_like(input_x), dxdt], dim=1)
#
#
# class LiquidNeuralNetwork(nn.Module):
#     def __init__(self, input_size, hidden_size, output_size, sequence_length,
#                  solver='dopri5', odeint_kwargs=None):
#         super().__init__()
#         self.input_size = input_size
#         self.hidden_size = hidden_size
#         self.output_size = output_size
#         self.sequence_length = sequence_length
#         self.solver = solver
#         self.odeint_kwargs = odeint_kwargs or {'rtol': 1e-6, 'atol': 1e-8}
#         self.ltc_cell = LTCCell(input_size, hidden_size)
#         self.output_layer = nn.Linear(hidden_size, output_size)
#
#     def forward(self, x):
#         # x: (batch, seq_len, input_size)
#         batch_size = x.size(0)
#         h = torch.zeros(batch_size, self.hidden_size, device=x.device)
#         for t in range(self.sequence_length):
#             input_t = x[:, t, :]
#             combined = torch.cat([input_t, h], dim=1)
#             t_span = torch.tensor([0.0, 1.0], device=x.device)
#             solution = odeint(self.ltc_cell, combined, t_span,
#                               method=self.solver, **self.odeint_kwargs)
#             h = solution[-1][:, self.input_size:]
#         return self.output_layer(h)
#
#
# # ================== 数据 ==================
# def load_data(data_path):
#     df = pd.read_csv(data_path)
#     df = df.drop(columns=[c for c in ['split', 'Reinforcement Type'] if c in df.columns])
#     df = df[FEATURE_COLS + [TARGET_COL]].dropna()
#     print(f"完整数据集形状: {df.shape}")
#     X = df[FEATURE_COLS].values.astype(np.float32)
#     y = df[TARGET_COL].values.astype(np.float32)
#     return X, y
#
#
# def split_dataset(X, y):
#     X_train, X_temp, y_train, y_temp = train_test_split(
#         X, y, test_size=N_VAL + N_TEST, random_state=SEED)
#     X_val, X_test, y_val, y_test = train_test_split(
#         X_temp, y_temp, test_size=N_TEST, random_state=SEED)
#     assert (X_train.shape[0], X_val.shape[0], X_test.shape[0]) == (N_TRAIN, N_VAL, N_TEST)
#     print(f"训练/验证/测试: {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}")
#     return X_train, X_val, X_test, y_train, y_val, y_test
#
#
# def preprocess(X_train, X_val, X_test):
#     scaler = StandardScaler()
#     X_train_pp = scaler.fit_transform(X_train).astype(np.float32)
#     X_val_pp = scaler.transform(X_val).astype(np.float32)
#     X_test_pp = scaler.transform(X_test).astype(np.float32)
#     return X_train_pp, X_val_pp, X_test_pp, scaler
#
#
# def compute_metrics(y_true, y_pred):
#     mse = mean_squared_error(y_true, y_pred)
#     rmse = np.sqrt(mse)
#     mae = mean_absolute_error(y_true, y_pred)
#     r2 = r2_score(y_true, y_pred)
#     mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
#     return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2, 'MAPE(%)': mape}
#
#
# def append_skip_row():
#     row = {
#         'Category': CATEGORY, 'Model': MODEL_NAME,
#         'MSE': 'N/A', 'RMSE': 'N/A', 'MAE': 'N/A',
#         'R²': 'N/A', 'MAPE(%)': 'N/A', 'Params': 'N/A',
#     }
#     df = pd.DataFrame([row])
#     if os.path.exists(CSV_OUT):
#         old = pd.read_csv(CSV_OUT)
#         df = pd.concat([old[old['Model'] != MODEL_NAME], df], ignore_index=True)
#     df.to_csv(CSV_OUT, index=False)
#
#
# def append_result_row(metrics, params, r2_std=None):
#     row = {
#         'Category': CATEGORY, 'Model': MODEL_NAME,
#         'MSE': round(metrics['MSE'], 6),
#         'RMSE': round(metrics['RMSE'], 6),
#         'MAE': round(metrics['MAE'], 6),
#         'R²': round(metrics['R²'], 6),
#         'MAPE(%)': round(metrics['MAPE(%)'], 6),
#         'Params': params,
#     }
#     if r2_std is not None:
#         row['R²_std'] = round(r2_std, 6)
#     df = pd.DataFrame([row])
#     if os.path.exists(CSV_OUT):
#         old = pd.read_csv(CSV_OUT)
#         df = pd.concat([old[old['Model'] != MODEL_NAME], df], ignore_index=True)
#     df.to_csv(CSV_OUT, index=False)
#     print(f"\n结果已写入 {CSV_OUT}")
#
#
# def append_info(skipped=False):
#     from sklearn import __version__ as sk_version
#     lines = ["=" * 60]
#     if skipped:
#         lines += [
#             f"模型: {MODEL_NAME} (Category: {CATEGORY}) - **已跳过**",
#             f"原因: torchdiffeq 导入失败: {_TORCHDIFFEQ_ERROR}",
#             "=" * 60,
#         ]
#     else:
#         params = count_params()
#         lines += [
#             f"模型: {MODEL_NAME} (Category: {CATEGORY})",
#             f"特征数: 7（删除 'split' 与 'Reinforcement Type'）; 划分: {N_TRAIN}/{N_VAL}/{N_TEST}; SEED={SEED}",
#             f"预处理: StandardScaler(仅训练集 fit)",
#             f"架构: LTCCell(input=7, hidden={HIDDEN_SIZE}) + odeint(solver={SOLVER}) + Linear({HIDDEN_SIZE},1)",
#             f"输入: reshape → (batch, seq_len={SEQUENCE_LENGTH}, input_dim=7)",
#             f"训练超参: lr={LR}, adam, MSE, epochs={EPOCHS}, batch_size={BATCH_SIZE}, patience={PATIENCE}（无 LR 调度）",
#             f"随机性处理: {N_RUNS} 次独立运行, seed={RUN_SEEDS}; R² 列报告均值±std",
#             f"Params: {params}",
#             f"说明: hidden_size={HIDDEN_SIZE} 为原版备选配置, 旨在将模型容量控制在 LSTM 以下",
#             f"软件版本: sklearn={sk_version}, torch={torch.__version__}, numpy={np.__version__}",
#             "=" * 60,
#         ]
#     with open(INFO_OUT, 'a', encoding='utf-8') as f:
#         f.write('\n'.join(lines) + '\n')
#
#
# def count_params():
#     model = LiquidNeuralNetwork(7, HIDDEN_SIZE, 1, SEQUENCE_LENGTH, solver=SOLVER)
#     return int(sum(p.numel() for p in model.parameters()))
#
#
# def set_all_seeds(s):
#     np.random.seed(s)
#     torch.manual_seed(s)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(s)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False
#
#
# def single_run(X_train_pp, y_train, X_test_pp, y_test, run_seed):
#     """单次训练+评估"""
#     set_all_seeds(run_seed)
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
#     # reshape → (batch, seq_len=1, input_dim=7)
#     X_tr = torch.tensor(X_train_pp, dtype=torch.float32).unsqueeze(1)
#     y_tr = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
#     X_te = torch.tensor(X_test_pp, dtype=torch.float32).unsqueeze(1)
#
#     n_val = int(0.1 * len(X_tr))
#     X_tr2, X_val2 = X_tr[:-n_val], X_tr[-n_val:]
#     y_tr2, y_val2 = y_tr[:-n_val], y_tr[-n_val:]
#
#     train_loader = DataLoader(TensorDataset(X_tr2, y_tr2), batch_size=BATCH_SIZE, shuffle=True)
#     val_loader = DataLoader(TensorDataset(X_val2, y_val2), batch_size=BATCH_SIZE, shuffle=False)
#
#     model = LiquidNeuralNetwork(7, HIDDEN_SIZE, 1, SEQUENCE_LENGTH, solver=SOLVER).to(device)
#     criterion = nn.MSELoss()
#     optimizer = optim.Adam(model.parameters(), lr=LR)
#
#     best_val_loss = float('inf')
#     best_state = None
#     patience_counter = 0
#
#     for epoch in range(EPOCHS):
#         model.train()
#         for bx, by in train_loader:
#             bx, by = bx.to(device), by.to(device)
#             optimizer.zero_grad()
#             loss = criterion(model(bx), by)
#             loss.backward()
#             optimizer.step()
#
#         model.eval()
#         val_loss_total = 0.0
#         with torch.no_grad():
#             for bx, by in val_loader:
#                 bx, by = bx.to(device), by.to(device)
#                 val_loss_total += criterion(model(bx), by).item() * bx.size(0)
#         val_loss = val_loss_total / len(X_val2)
#
#         if val_loss < best_val_loss:
#             best_val_loss = val_loss
#             best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
#             patience_counter = 0
#         else:
#             patience_counter += 1
#             if patience_counter >= PATIENCE:
#                 break
#
#     model.load_state_dict(best_state)
#     model.eval()
#     with torch.no_grad():
#         y_pred = model(X_te.to(device)).cpu().numpy().flatten()
#
#     metrics = compute_metrics(y_test, y_pred)
#     params = int(sum(p.numel() for p in model.parameters()))
#     return metrics, params
#
#
# def main():
#     print("\n" + "=" * 70)
#     print(f" Experiment I - {MODEL_NAME} (7 特征, {N_RUNS} 次独立运行)")
#     print("=" * 70)
#
#     if not _TORCHDIFFEQ_AVAILABLE:
#         print(f">>> 跳过: torchdiffeq 不可用 ({_TORCHDIFFEQ_ERROR}) <<<")
#         append_skip_row()
#         append_info(skipped=True)
#         return
#
#     print(f" 设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
#
#     data_path = 'processed_slope_stability_dataset.csv'
#     if not os.path.exists(data_path):
#         print(f"错误: 数据文件 {data_path} 不存在")
#         return
#
#     X, y = load_data(data_path)
#     X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
#     X_train_pp, X_val_pp, X_test_pp, _ = preprocess(X_train, X_val, X_test)
#
#     all_metrics = []
#     params = None
#
#     for i, run_seed in enumerate(RUN_SEEDS, 1):
#         print(f"\n--- 第 {i}/{N_RUNS} 次运行 (seed={run_seed}) ---")
#         m, p = single_run(X_train_pp, y_train, X_test_pp, y_test, run_seed)
#         all_metrics.append(m)
#         if params is None:
#             params = p
#         print(f"  R² = {m['R²']:.4f}, MSE = {m['MSE']:.6f}, MAPE = {m['MAPE(%)']:.2f}%")
#
#     avg = {}
#     for key in ['MSE', 'RMSE', 'MAE', 'R²', 'MAPE(%)']:
#         vals = [m[key] for m in all_metrics]
#         avg[key] = float(np.mean(vals))
#     r2_vals = [m['R²'] for m in all_metrics]
#     r2_std = float(np.std(r2_vals, ddof=1))
#
#     print("\n===== 测试集评估结果 (3 次运行均值) =====")
#     print(f"  MSE  : {avg['MSE']:.6f} ± {np.std([m['MSE'] for m in all_metrics], ddof=1):.6f}")
#     print(f"  RMSE : {avg['RMSE']:.6f}")
#     print(f"  MAE  : {avg['MAE']:.6f} ± {np.std([m['MAE'] for m in all_metrics], ddof=1):.6f}")
#     print(f"  R²   : {avg['R²']:.4f} ± {r2_std:.4f}")
#     print(f"  MAPE : {avg['MAPE(%)']:.2f}% ± {np.std([m['MAPE(%)'] for m in all_metrics], ddof=1):.2f}%")
#     print(f"  Params (总可学习参数): {params}")
#
#     append_result_row(avg, params, r2_std)
#     append_info(skipped=False)
#
#     print(f"\n===== {MODEL_NAME} 完成 =====")
#
#
# if __name__ == "__main__":
#     main()