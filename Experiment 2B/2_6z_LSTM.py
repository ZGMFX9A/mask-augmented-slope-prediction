import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
import json
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ================== 全局配置 ==================
SEED = 42


def set_seed(seed=SEED):
    """统一随机种子（LSTM 训练有随机性，每次训练前调用以保证可复现）"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {DEVICE}")

OUTPUT_DIR = 'lstm_noise_robustness_7feat'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'models'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'experiment_iib1'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'experiment_iib2'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'experiment_iib3'), exist_ok=True)

# 噪声实验参数
NOISE_LEVELS = [0.05, 0.10, 0.15]   # α
NOISE_COPIES = 5                     # K: 噪声增强副本数
MASK_COPIES = 10                     # mask 增强副本数（与 II-A 一致）
N_TRIALS = 5                         # 每条件试验次数

# LSTM 训练参数（与 II-A 完全一致）
BATCH_SIZE = 128
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.2
EPOCHS = 300
LR = 1e-3
PATIENCE = 30

# 特征名称（动态定位索引）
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
PORE_COL_NAME = 'Pore Water Pressure Ratio'
OTHER_CONTINUOUS_NAMES = [
    'Unit Weight (kN/m³)',
    'Cohesion (kPa)',
    'Internal Friction Angle (°)',
    'Slope Angle (°)',
    'Slope Height (m)',
]

# 数据划分
N_TRAIN, N_VAL, N_TEST = 5400, 1800, 1800


# ================== 1. 数据加载（7 特征） ==================
def load_data(data_path):
    df = pd.read_csv(data_path)
    df = df[FEATURE_COLS + [TARGET_COL]].dropna()
    print(f"完整数据集形状: {df.shape}")
    X = df[FEATURE_COLS].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(np.float64)
    return X, y


# ================== 2. 数据划分（固定 5400/1800/1800） ==================
def split_dataset(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=N_VAL + N_TEST, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=N_TEST, random_state=SEED)
    assert (X_train.shape[0], X_val.shape[0], X_test.shape[0]) == (N_TRAIN, N_VAL, N_TEST), \
        f"划分必须为 {N_TRAIN}/{N_VAL}/{N_TEST}"
    print(f"训练/验证/测试: {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ================== 3. 预处理（StandardScaler 仅训练集 fit） ==================
def preprocess_features(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train_pp = scaler.fit_transform(X_train).astype(np.float32)
    X_val_pp = scaler.transform(X_val).astype(np.float32)
    X_test_pp = scaler.transform(X_test).astype(np.float32)
    print(f"特征数: {X_train_pp.shape[1]} (7)")
    return X_train_pp, X_val_pp, X_test_pp, scaler


# ================== 4. 噪声注入（标准化空间） ==================
def add_gaussian_noise(X, feature_indices, alpha, random_state):
    """标准化空间加噪 ε ~ N(0, α²)，不修改原数组（float32）"""
    rng = np.random.RandomState(random_state)
    X_noisy = X.copy().astype(np.float32)
    for idx in feature_indices:
        noise = rng.normal(0.0, alpha, X_noisy.shape[0]).astype(np.float32)
        X_noisy[:, idx] += noise
    return X_noisy


def generate_noise_augmented_data(X, y, feature_indices, alpha,
                                  n_copies=NOISE_COPIES, base_seed=SEED):
    """原始数据 + n_copies 份独立噪声副本（每份全样本加噪）"""
    X_list = [X.copy().astype(np.float32)]
    y_list = [y.copy().astype(np.float32)]
    for i in range(n_copies):
        seed = base_seed * 2000 + int(alpha * 10000) + i
        X_list.append(add_gaussian_noise(X, feature_indices, alpha, random_state=seed))
        y_list.append(y.copy().astype(np.float32))
    X_aug = np.vstack(X_list).astype(np.float32)
    y_aug = np.hstack(y_list).astype(np.float32)
    print(f"  噪声增强 (α={alpha:.2f}): {X.shape[0]} → {X_aug.shape[0]} 样本 "
          f"(原始 + {n_copies} 份噪声副本)")
    return X_aug, y_aug


# ================== 5. 缺失注入（复用 II-A 逻辑） ==================
def mask_single_feature_minus1(X, pore_idx, mask_ratio, random_state):
    rng = np.random.RandomState(random_state)
    n_samples = X.shape[0]
    mask = rng.rand(n_samples) < mask_ratio
    X_miss = X.copy().astype(np.float32)
    X_miss[mask, pore_idx] = -1.0
    return X_miss


def augment_training_data_mask(X_train, y_train, pore_idx,
                               n_aug=MASK_COPIES, base_seed=SEED):
    """mask 增强（与 II-A 完全一致：10 轮，缺失比例 0.3~0.9）"""
    X_aug_list = [X_train.copy().astype(np.float32)]
    y_aug_list = [y_train.copy().astype(np.float32)]
    rng = np.random.RandomState(base_seed)
    for i in range(n_aug):
        ratio = rng.uniform(0.3, 0.9)
        X_aug_list.append(mask_single_feature_minus1(
            X_train, pore_idx, ratio, random_state=base_seed * 1000 + i))
        y_aug_list.append(y_train.copy().astype(np.float32))
    X_aug = np.vstack(X_aug_list).astype(np.float32)
    y_aug = np.hstack(y_aug_list).astype(np.float32)
    print(f"  Mask增强: {X_train.shape[0]} → {X_aug.shape[0]} 样本 "
          f"(原始 + {n_aug} 份 mask 副本)")
    return X_aug, y_aug


# ================== 6. LSTM 模型定义 ==================
class LSTMRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
                 dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len=1, input_dim)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out).squeeze(1)


# ================== 7. 训练与推理 ==================
def numpy_to_loader(X, y, batch_size=BATCH_SIZE, shuffle=True):
    """numpy → DataLoader（LSTM 三维输入）"""
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1)   # (N, 1, F)
    y_t = torch.tensor(y, dtype=torch.float32)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)


def train_lstm_model(X_train, y_train, X_val, y_val, model_name,
                     epochs=EPOCHS, lr=LR, patience=PATIENCE):
    """训练 LSTM（与 II-A 一致：无调度器，早停于干净 val）"""
    train_loader = numpy_to_loader(X_train, y_train, shuffle=True)
    val_loader = numpy_to_loader(X_val, y_val, shuffle=False)

    input_dim = X_train.shape[1]
    model = LSTMRegressor(input_dim=input_dim).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                val_loss += criterion(model(batch_x), batch_y).item() * batch_x.size(0)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            counter += 1
            if counter >= patience:
                print(f"  [{model_name}] 早停于 epoch {epoch + 1}, best_val_loss={best_loss:.6f}")
                break

        if (epoch + 1) % 50 == 0:
            print(f"  [{model_name}] Epoch {epoch + 1}/{epochs}, "
                  f"train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

    model.load_state_dict(best_state)
    print(f"  [{model_name}] 训练完成, best_val_loss={best_loss:.6f}")
    return model


def predict_lstm(model, X):
    """LSTM 推理：numpy 输入 → numpy 输出"""
    loader = numpy_to_loader(X, np.zeros(X.shape[0], dtype=np.float32), shuffle=False)
    model.eval()
    preds = []
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_x = batch_x.to(DEVICE)
            preds.append(model(batch_x).cpu().numpy())
    return np.concatenate(preds)


# ================== 8. 评估 ==================
def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2, 'MAPE': mape}


def evaluate_on_condition_lstm(model, X_test, y_test, condition_id, n_trials=N_TRIALS,
                               **kwargs):
    """LSTM 版统一评估函数。condition_id 为确定性试验种子来源（修复 hash() 不可复现问题）。"""
    results = []
    for trial in range(n_trials):
        seed = SEED * 10000 + condition_id * 100 + trial   # 确定性种子
        X_cond = X_test.copy().astype(np.float32)

        # 1) 缺失注入
        if kwargs.get('mask_pore') is not None:
            mask_ratio = kwargs['mask_pore']
            pore_idx = kwargs['pore_idx']
            rng = np.random.RandomState(seed)
            mask = rng.rand(X_cond.shape[0]) < mask_ratio
            X_cond[mask, pore_idx] = -1.0

        # 2) 噪声注入（与 mask 种子独立）
        if kwargs.get('add_noise', False):
            X_cond = add_gaussian_noise(
                X_cond, kwargs['noise_indices'], kwargs['alpha'],
                random_state=seed + 1)

        y_pred = predict_lstm(model, X_cond)
        results.append(compute_metrics(y_test, y_pred))

    avg = {k: np.mean([r[k] for r in results]) for k in results[0]}
    std = {k: np.std([r[k] for r in results]) for k in results[0]}
    return avg, std


# ================== 9. 主实验 ==================
def main():
    print("\n" + "=" * 70)
    print(" 边坡稳定性预测 — 噪声鲁棒性实验 II-B (LSTM, 7 特征)")
    print("=" * 70)

    data_path = 'processed_slope_stability_dataset.csv'
    if not os.path.exists(data_path):
        print(f"错误: 数据文件 {data_path} 不存在")
        return

    # ---------- 9.0 数据 ----------
    X, y = load_data(data_path)
    X_train_orig, X_val_orig, X_test_orig, y_train, y_val, y_test = split_dataset(X, y)
    X_train_full, X_val_full, X_test_full, scaler = preprocess_features(
        X_train_orig, X_val_orig, X_test_orig)
    y_train_np = y_train.astype(np.float32)
    y_val_np = y_val.astype(np.float32)
    y_test_np = y_test.astype(np.float32)

    joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'models', 'lstm_scaler.joblib'))

    # ---------- 9.1 特征索引（动态定位） ----------
    proc_cols = FEATURE_COLS
    pore_idx = proc_cols.index(PORE_COL_NAME)
    pore_indices = [pore_idx]
    other_cont_indices = [proc_cols.index(n) for n in OTHER_CONTINUOUS_NAMES]
    all_cont_indices = sorted(set(pore_indices + other_cont_indices))
    print(f"\n特征索引: Pore={pore_idx}, 其他连续={other_cont_indices}, 全部连续={all_cont_indices}")

    # ---------- 9.2 训练 5 个模型 ----------
    print("\n" + "-" * 50)
    print(" 阶段 0: 训练所有模型 (LSTM, 每个约需数分钟)")
    print("-" * 50)
    models = {}
    model_paths = {}

    print("\n[模型 1/5] 标准训练")
    set_seed(SEED)
    models['standard'] = train_lstm_model(
        X_train_full, y_train_np, X_val_full, y_val_np, 'Standard')
    model_paths['standard'] = os.path.join(OUTPUT_DIR, 'models', 'lstm_standard_model.pth')
    torch.save(models['standard'].state_dict(), model_paths['standard'])
    joblib.dump(models['standard'], os.path.join(OUTPUT_DIR, 'models', 'lstm_standard_model.joblib'))

    for alpha in NOISE_LEVELS:
        print(f"\n[模型] 噪声增强 α={alpha:.2f}")
        X_aug, y_aug = generate_noise_augmented_data(
            X_train_full, y_train_np, pore_indices, alpha)
        key = f'noise_aug_{int(alpha * 100):03d}'
        set_seed(SEED)
        models[key] = train_lstm_model(
            X_aug, y_aug, X_val_full, y_val_np, f'NoiseAug-α={alpha:.2f}')
        model_paths[key] = os.path.join(OUTPUT_DIR, 'models', f'lstm_{key}_model.pth')
        torch.save(models[key].state_dict(), model_paths[key])
        joblib.dump(models[key], os.path.join(OUTPUT_DIR, 'models', f'lstm_{key}_model.joblib'))

    print("\n[模型 5/5] Mask+Noise 联合增强 (α=0.15)")
    X_mask_aug, y_mask_aug = augment_training_data_mask(X_train_full, y_train_np, pore_idx)
    X_noise_only, y_noise_only = generate_noise_augmented_data(
        X_train_full, y_train_np, pore_indices, alpha=0.15, n_copies=NOISE_COPIES)
    X_noise_copies_only = X_noise_only[X_train_full.shape[0]:]   # 去掉第一份原始数据
    y_noise_copies_only = y_noise_only[X_train_full.shape[0]:]
    X_joint_aug = np.vstack([X_mask_aug, X_noise_copies_only]).astype(np.float32)
    y_joint_aug = np.hstack([y_mask_aug, y_noise_copies_only]).astype(np.float32)
    print(f"  联合增强: {X_joint_aug.shape[0]} 样本 "
          f"(mask {X_mask_aug.shape[0]} + 噪声 {X_noise_copies_only.shape[0]})")
    set_seed(SEED)
    models['joint'] = train_lstm_model(
        X_joint_aug, y_joint_aug, X_val_full, y_val_np, 'Joint-Mask+Noise')
    model_paths['joint'] = os.path.join(OUTPUT_DIR, 'models', 'lstm_joint_model.pth')
    torch.save(models['joint'].state_dict(), model_paths['joint'])
    joblib.dump(models['joint'], os.path.join(OUTPUT_DIR, 'models', 'lstm_joint_model.joblib'))

    print(f"\n所有模型已保存至 {os.path.join(OUTPUT_DIR, 'models')}/")

    # ============================================================
    # II-B-1: 标准训练模型 → 噪声测试集
    # ============================================================
    print("\n" + "=" * 70)
    print(" 实验 II-B-1: 标准训练模型的固有噪声脆弱性")
    print("=" * 70)

    iib1_results = []
    conditions_b1 = [('Clean', False, [], 0.0)] + \
                    [(f'Noise α={alpha:.2f}', True, pore_indices, alpha)
                     for alpha in NOISE_LEVELS]

    for cid, (cond_name, add_noise, noise_idx, alpha) in enumerate(conditions_b1):
        avg, std = evaluate_on_condition_lstm(
            models['standard'], X_test_full, y_test_np, cid,
            add_noise=add_noise, noise_indices=noise_idx, alpha=alpha)
        iib1_results.append({
            'Test Condition': cond_name,
            'Noise Level α': alpha if add_noise else 0.0,
            'R²_raw': avg['R²'], 'R²_std': std['R²'],
            'RMSE_raw': avg['RMSE'], 'RMSE_std': std['RMSE'],
            'MAPE_raw': avg['MAPE'], 'MAPE_std': std['MAPE'],
        })
        print(f"  {cond_name:20s}: R² = {avg['R²']:.4f} ± {std['R²']:.4f}, "
              f"RMSE = {avg['RMSE']:.4f}, MAPE = {avg['MAPE']:.2f}%")

    df_b1 = pd.DataFrame(iib1_results)
    df_b1.to_csv(os.path.join(OUTPUT_DIR, 'experiment_iib1', 'iib1_results.csv'), index=False)

    alphas_plot = [0.0] + NOISE_LEVELS
    r2_means_b1 = [r['R²_raw'] for r in iib1_results]
    r2_stds_b1 = [r['R²_std'] for r in iib1_results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(alphas_plot, r2_means_b1, yerr=r2_stds_b1, marker='o', capsize=5,
                linewidth=2, markersize=8, color='#d62728', label='Standard Training')
    ax.set_xlabel('Noise Level α (Gaussian σ = α in standardized space)')
    ax.set_ylabel('R²')
    ax.set_title('II-B-1: Standard Model R² Degradation under Sensor Noise (LSTM)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=max(0, min(r2_means_b1) - 0.15), top=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'experiment_iib1', 'iib1_degradation_curve.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nII-B-1 已保存至 {os.path.join(OUTPUT_DIR, 'experiment_iib1')}/")

    # ============================================================
    # II-B-2: 噪声增强训练 → 干净 + 匹配噪声
    # ============================================================
    print("\n" + "=" * 70)
    print(" 实验 II-B-2: 噪声增强的保护效果与精度代价")
    print("=" * 70)

    iib2_full_results = []
    cid_counter = 0
    for alpha in NOISE_LEVELS:
        model = models[f'noise_aug_{int(alpha * 100):03d}']
        print(f"\n--- α = {alpha:.2f} ---")
        conds = [('Clean (精度代价)', False, [], 0.0),
                 (f'Noise α={alpha:.2f} (保护效果)', True, pore_indices, alpha)]
        for cond_name, add_noise, noise_idx, a in conds:
            avg, std = evaluate_on_condition_lstm(
                model, X_test_full, y_test_np, cid_counter,
                add_noise=add_noise, noise_indices=noise_idx, alpha=a)
            cid_counter += 1
            iib2_full_results.append({
                'Training': f'Noise-Aug α={alpha:.2f}',
                'Test Condition': cond_name,
                'Noise Level α': a if add_noise else 0.0,
                'R²_raw': avg['R²'], 'R²_std': std['R²'],
                'RMSE_raw': avg['RMSE'],
            })
            print(f"    {cond_name:30s}: R² = {avg['R²']:.4f} ± {std['R²']:.4f}, "
                  f"RMSE = {avg['RMSE']:.4f}")

    # 核心对比表: Standard vs Noise-Aug @ α=0.15 噪声测试
    std_at_015 = [r for r in iib1_results if r['Noise Level α'] == 0.15][0]
    na_at_015 = [r for r in iib2_full_results
                 if r['Noise Level α'] == 0.15 and '保护效果' in r['Test Condition']][0]
    comparison_b2 = pd.DataFrame([
        {'Training Strategy': 'Standard Training',
         'R² on Noisy Test (α=0.15)': std_at_015['R²_raw'],
         'R²_std': std_at_015['R²_std']},
        {'Training Strategy': 'Noise-Augmented Training (α=0.15)',
         'R² on Noisy Test (α=0.15)': na_at_015['R²_raw'],
         'R²_std': na_at_015['R²_std']},
    ])
    comparison_b2['R² Recovery'] = comparison_b2['R² on Noisy Test (α=0.15)'].diff().fillna(0)
    print("\n===== II-B-2 核心对比 (α=0.15 噪声测试集) =====")
    print(comparison_b2.to_string(index=False))

    df_b2 = pd.DataFrame(iib2_full_results)
    df_b2.to_csv(os.path.join(OUTPUT_DIR, 'experiment_iib2', 'iib2_full_results.csv'), index=False)
    comparison_b2.to_csv(os.path.join(OUTPUT_DIR, 'experiment_iib2', 'iib2_core_comparison.csv'),
                         index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(alphas_plot, r2_means_b1, yerr=r2_stds_b1, marker='o', capsize=5,
                linewidth=2, markersize=8, color='#d62728',
                label='Standard Training → Noisy Test', linestyle='--')
    na_noisy_r2, na_noisy_std, na_clean_r2, na_clean_std = [], [], [], []
    for alpha in NOISE_LEVELS:
        r_noisy = [r for r in iib2_full_results
                   if r['Training'] == f'Noise-Aug α={alpha:.2f}' and r['Noise Level α'] == alpha][0]
        r_clean = [r for r in iib2_full_results
                   if r['Training'] == f'Noise-Aug α={alpha:.2f}' and r['Noise Level α'] == 0.0][0]
        na_noisy_r2.append(r_noisy['R²_raw']); na_noisy_std.append(r_noisy['R²_std'])
        na_clean_r2.append(r_clean['R²_raw']); na_clean_std.append(r_clean['R²_std'])
    ax.errorbar(NOISE_LEVELS, na_noisy_r2, yerr=na_noisy_std, marker='s', capsize=5,
                linewidth=2, markersize=8, color='#1f77b4',
                label='Noise-Aug Training → Matching Noisy Test')
    ax.errorbar(NOISE_LEVELS, na_clean_r2, yerr=na_clean_std, marker='^', capsize=5,
                linewidth=2, markersize=8, color='#2ca02c',
                label='Noise-Aug Training → Clean Test (精度代价)')
    ax.set_xlabel('Noise Level α')
    ax.set_ylabel('R²')
    ax.set_title('II-B-2: Noise-Augmented Training Protection Effect (LSTM)')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    all_r2 = [x for x in [min(r2_means_b1), min(na_noisy_r2)] if not np.isnan(x)]
    ax.set_ylim(bottom=max(0, min(all_r2) - 0.15) if all_r2 else 0, top=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'experiment_iib2', 'iib2_protection_effect.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nII-B-2 已保存至 {os.path.join(OUTPUT_DIR, 'experiment_iib2')}/")

    # ============================================================
    # II-B-3: Mask+Noise 联合增强 → 联合压力测试
    # ============================================================
    print("\n" + "=" * 70)
    print(" 实验 II-B-3: 联合增强模型 — 联合压力测试")
    print("=" * 70)

    joint_test_conditions = [
        ('Clean (基线)', None, False, [], 0.0),
        ('100% Missing Only', 1.0, False, [], 0.0),
        ('15% Noise Only (Pore)', None, True, pore_indices, 0.15),
        ('100% Missing + 15% Noise (Other Feats)', 1.0, True, other_cont_indices, 0.15),
    ]
    iib3_results = []
    for cid, (cond_name, mask_ratio, add_noise, noise_idx, alpha) in enumerate(joint_test_conditions):
        avg, std = evaluate_on_condition_lstm(
            models['joint'], X_test_full, y_test_np, cid,
            add_noise=add_noise, noise_indices=noise_idx, alpha=alpha,
            mask_pore=mask_ratio, pore_idx=pore_idx)
        noise_target = ('Pore' if noise_idx == pore_indices
                        else 'Other 5 feat' if noise_idx == other_cont_indices else 'None')
        iib3_results.append({
            'Test Condition': cond_name,
            'Mask Ratio': mask_ratio if mask_ratio else 0.0,
            'Noise α': alpha,
            'Noise Target': noise_target,
            'R²_raw': avg['R²'], 'R²_std': std['R²'],
            'RMSE_raw': avg['RMSE'],
        })
        print(f"  {cond_name:45s}: R² = {avg['R²']:.4f} ± {std['R²']:.4f}, "
              f"RMSE = {avg['RMSE']:.4f}, MAPE = {avg['MAPE']:.2f}%")

    clean_r2 = iib3_results[0]['R²_raw']
    missing_only_r2 = iib3_results[1]['R²_raw']
    noise_only_r2 = iib3_results[2]['R²_raw']
    joint_r2 = iib3_results[3]['R²_raw']
    print(f"\n===== II-B-3 关键发现 =====")
    print(f"  干净基线:                  R² = {clean_r2:.4f}")
    print(f"  100%缺失 (无噪声):          R² = {missing_only_r2:.4f}  (Δ = {clean_r2 - missing_only_r2:.4f})")
    print(f"  15%噪声 (无缺失):           R² = {noise_only_r2:.4f}  (Δ = {clean_r2 - noise_only_r2:.4f})")
    print(f"  100%缺失 + 15%噪声 (联合):  R² = {joint_r2:.4f}  (Δ = {clean_r2 - joint_r2:.4f})")

    df_b3 = pd.DataFrame(iib3_results)
    df_b3.to_csv(os.path.join(OUTPUT_DIR, 'experiment_iib3', 'iib3_joint_stress_results.csv'),
                 index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    conditions = [r['Test Condition'] for r in iib3_results]
    r2_vals = [r['R²_raw'] for r in iib3_results]
    r2_errs = [r['R²_std'] for r in iib3_results]
    colors = ['#2ca02c', '#ff7f0e', '#1f77b4', '#d62728']
    bars = ax.bar(range(len(conditions)), r2_vals, yerr=r2_errs, capsize=8,
                  color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, fontsize=9, rotation=15)
    ax.set_ylabel('R²')
    ax.set_title('II-B-3: Joint Stress Test — Mask+Noise Jointly Augmented Model (LSTM)')
    ax.set_ylim(bottom=max(0, min(r2_vals) - 0.1), top=1.02)
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'experiment_iib3', 'iib3_joint_stress.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nII-B-3 已保存至 {os.path.join(OUTPUT_DIR, 'experiment_iib3')}/")

    # ============================================================
    # 汇总 + 实验信息
    # ============================================================
    summary = {
        'Model': 'LSTM',
        'II-B-1 (Standard → Noisy α=0.15) R²': std_at_015['R²_raw'],
        'II-B-2 (Noise-Aug → Noisy α=0.15) R²': na_at_015['R²_raw'],
        'II-B-2 R² Recovery': na_at_015['R²_raw'] - std_at_015['R²_raw'],
        'II-B-3 (Joint → 100%Miss+15%Noise) R²': joint_r2,
        'II-B-3 (Joint → Clean) R²': clean_r2,
        'Joint Degradation (Clean → Worst)': clean_r2 - joint_r2,
    }
    with open(os.path.join(OUTPUT_DIR, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n汇总已保存至 {os.path.join(OUTPUT_DIR, 'summary.json')}")

    info_path = os.path.join(OUTPUT_DIR, 'experiment_info.txt')
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("实验名称: LSTM Experiment II-B 噪声鲁棒性 (7 特征)\n")
        f.write("=" * 60 + "\n")
        f.write(f"\n[1] 特征: {FEATURE_COLS}\n")
        f.write(f"  目标: {TARGET_COL}\n")
        f.write(f"\n[2] 划分: train/val/test = {N_TRAIN}/{N_VAL}/{N_TEST}, SEED={SEED}\n")
        f.write("  预处理: StandardScaler（仅训练集 fit）\n")
        f.write("\n[3] 模型架构（与 II-A 完全一致）: LSTM(input=7, hidden=64, "
                "layers=2, dropout=0.2) → Linear(64→1)\n")
        f.write("  输入格式: (batch, seq_len=1, features)，取最后时间步输出\n")
        f.write("\n[4] 训练超参（与 II-A 完全一致）: Adam(lr=1e-3), MSELoss, "
                "epochs=300, patience=30, batch_size=128, seed=42\n")
        f.write("  早停验证集: 干净 val 1800 条；不使用学习率调度器\n")
        f.write("  每次模型训练前重置随机种子（set_seed）\n")
        f.write(f"\n[5] 噪声协议: ε~N(0,α²) 标准化空间, α={NOISE_LEVELS}, "
                f"Level1 仅 Pore, K={NOISE_COPIES} 副本\n")
        f.write(f"  mask 增强: {MASK_COPIES} 轮, 比例 0.3~0.9, -1 填充（同 II-A）\n")
        f.write(f"  joint 训练集: mask 59400 + 噪声副本 27000 = 86400\n")
        f.write(f"\n[6] 评估: 每条件 {N_TRIALS} 次试验, 均值±std, 指标 MSE/RMSE/MAE/R²/MAPE\n")
        f.write(f"  试验种子: SEED*10000 + condition_id*100 + trial（确定性）\n")
        f.write(f"\n[7] 输出: models/ (5 个模型 joblib + pth + scaler), "
                f"experiment_iib1~3/, summary.json\n")
    print(f"实验信息已保存至 {info_path}")

    print("\n" + "=" * 70)
    print(" 实验 II-B 全部完成！")
    print(f" 所有结果保存在: {OUTPUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()