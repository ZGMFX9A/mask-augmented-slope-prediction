import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ================== 全局配置 ==================
SEED = 42


def set_seed(seed=SEED):
    """统一随机种子（LSTM 训练有随机性，必须固定以保证可复现）"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 统一超参数（两种策略必须完全一致，禁止在此处改动）
LSTM_PARAMS = {
    'hidden_dim': 64,
    'num_layers': 2,
    'dropout': 0.2,
    'lr': 1e-3,
    'epochs': 300,
    'patience': 30,
    'batch_size': 128,
    'seed': SEED,
}

# 输出目录
OUT_STANDARD = 'lstm_standard_7feat'
OUT_MASKAUG  = 'lstm_maskaug_7feat'

# 数据划分
N_TRAIN, N_VAL, N_TEST = 5400, 1800, 1800

# 评估配置
TEST_MISSING_RATES = np.arange(0.0, 1.1, 0.1)   # 11 个缺失率梯度
N_TRIALS = 5
FILL_VALUE = -1.0

# Mask-Aug 配置
N_AUG = 10
AUG_RATIO_RANGE = (0.3, 0.9)


# ================== 1. 数据加载（7 特征） ==================
def load_data(data_path):
    df = pd.read_csv(data_path)
    df = df.dropna()
    print(f"完整数据集形状: {df.shape}")

    target = 'Factor of Safety (FS)'
    feature_cols = [
        'Unit Weight (kN/m³)',
        'Cohesion (kPa)',
        'Internal Friction Angle (°)',
        'Slope Angle (°)',
        'Slope Height (m)',
        'Pore Water Pressure Ratio',
        'Reinforcement Numeric'
    ]
    assert len(feature_cols) == 7, f"特征数必须为 7，当前为 {len(feature_cols)}"
    X = df[feature_cols].values.astype(np.float64)
    y = df[target].values.astype(np.float64)
    return X, y, feature_cols


# ================== 2. 数据划分（固定 5400/1800/1800） ==================
def split_dataset(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=N_VAL + N_TEST, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=N_TEST, random_state=SEED)

    assert (X_train.shape[0], X_val.shape[0], X_test.shape[0]) == (N_TRAIN, N_VAL, N_TEST), \
        f"划分结果必须为 {N_TRAIN}/{N_VAL}/{N_TEST}，实际 {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}"
    print(f"训练/验证/测试样本数: {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ================== 3. 预处理（StandardScaler 仅训练集 fit） ==================
def preprocess(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train_pp = scaler.fit_transform(X_train).astype(np.float32)
    X_val_pp = scaler.transform(X_val).astype(np.float32)
    X_test_pp = scaler.transform(X_test).astype(np.float32)
    return X_train_pp, X_val_pp, X_test_pp, scaler


# ================== 4. 缺失模拟（-1 填充，作用于标准化后特征） ==================
def mask_feature_minus1(X, col_idx, mask_ratio, random_state, fill_value=FILL_VALUE):
    rng = np.random.RandomState(random_state)
    X_miss = X.copy().astype(np.float32)
    mask = rng.rand(X_miss.shape[0]) < mask_ratio
    X_miss[mask, col_idx] = fill_value
    return X_miss


# ================== 5. Mask 数据增强（训练用） ==================
def augment_training_data_minus1(X_train, y_train, pore_idx, n_aug=N_AUG, base_seed=SEED):
    """干净数据 + n_aug 份缺失增强数据（每轮缺失比例随机 0.3~0.9，-1 填充）"""
    X_aug_list = [X_train.copy().astype(np.float32)]
    y_aug_list = [y_train.copy()]
    rng = np.random.RandomState(base_seed)
    ratios = []
    for i in range(n_aug):
        ratio = rng.uniform(*AUG_RATIO_RANGE)
        ratios.append(round(ratio, 4))
        X_miss = mask_feature_minus1(X_train, pore_idx, ratio,
                                     random_state=base_seed * 1000 + i)
        X_aug_list.append(X_miss)
        y_aug_list.append(y_train.copy())

    X_aug = np.vstack(X_aug_list)
    y_aug = np.hstack(y_aug_list)
    print(f"  Mask-Aug 增强: 原始 {X_train.shape[0]} 样本 + {n_aug} 份增强 → 共 {X_aug.shape[0]} 样本")
    print(f"  每轮缺失比例: {ratios}")
    return X_aug, y_aug, ratios


# ================== 6. 评估指标 ==================
def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2, 'MAPE': mape}


# ================== 7. LSTM 模型定义（两策略共用同一架构） ==================
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len=1, input_dim)
        out, _ = self.lstm(x)
        out = out[:, -1, :]          # 取最后时间步
        return self.fc(out).squeeze(-1)


# ================== 8. 训练（早停于干净验证集，保存最佳权重） ==================
def train_model(model, train_loader, val_loader, model_save_path):
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_PARAMS['lr'])

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(LSTM_PARAMS['epochs']):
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
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= LSTM_PARAMS['patience']:
                print(f"  早停于 epoch {epoch + 1}，最佳 val_loss: {best_val_loss:.6f}")
                break

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1}/{LSTM_PARAMS['epochs']}, "
                  f"train_loss: {train_loss:.6f}, val_loss: {val_loss:.6f}")

    model.load_state_dict(best_state)
    torch.save(best_state, model_save_path)
    return model, best_val_loss


# ================== 9. 推理 ==================
def predict_lstm(model, X):
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        preds = model(X_t).cpu().numpy()
    return preds


# ================== 10. 单策略完整实验（训练 + 评估 + 保存） ==================
def run_experiment(strategy, X_train_pp, X_val_pp, X_test_pp,
                   y_train, y_val, y_test, feature_names, pore_idx, pore_col, scaler):
    """strategy: 'standard' 或 'maskaug'，完整输出到对应目录并返回 summary"""
    assert strategy in ('standard', 'maskaug')
    output_dir = OUT_STANDARD if strategy == 'standard' else OUT_MASKAUG
    strategy_cn = '标准训练（无缺失增强）' if strategy == 'standard' else 'Mask-Aug（10轮缺失增强）'
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"策略: {strategy_cn}  |  输出目录: {output_dir}")
    print(f"{'=' * 70}")

    # ---------- 构建训练数据（两种策略唯一差异所在） ----------
    aug_ratios = None
    if strategy == 'standard':
        X_tr, y_tr = X_train_pp.copy(), y_train.copy().astype(np.float32)
        print(f"训练数据: 干净样本 {X_tr.shape[0]} 条（无增强、无插补）")
    else:
        X_tr, y_tr, aug_ratios = augment_training_data_minus1(
            X_train_pp, y_train, pore_idx, n_aug=N_AUG, base_seed=SEED)
        y_tr = y_tr.astype(np.float32)

    # ---------- 训练（每次训练前固定种子，保证两策略各自可复现） ----------
    set_seed(SEED)
    X_train_t = torch.tensor(X_tr, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_tr, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                              batch_size=LSTM_PARAMS['batch_size'], shuffle=True)

    X_val_t = torch.tensor(X_val_pp, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val.astype(np.float32), dtype=torch.float32)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t),
                            batch_size=LSTM_PARAMS['batch_size'], shuffle=False)

    print(f"训练 LSTM（统一超参数）: {LSTM_PARAMS}")
    model = LSTMModel(input_dim=X_tr.shape[1],
                      hidden_dim=LSTM_PARAMS['hidden_dim'],
                      num_layers=LSTM_PARAMS['num_layers'],
                      dropout=LSTM_PARAMS['dropout'])
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    pth_path = os.path.join(output_dir, f'lstm_{strategy}_model.pth')
    model, best_val_loss = train_model(model, train_loader, val_loader, pth_path)
    print(f"训练完成，最佳 val_loss: {best_val_loss:.6f}")

    # ---------- 保存模型 & scaler ----------
    model_path = os.path.join(output_dir, f'lstm_{strategy}_model.joblib')
    joblib.dump(model, model_path)
    scaler_path = os.path.join(output_dir, 'lstm_scaler.joblib')
    joblib.dump(scaler, scaler_path)
    print(f"模型已保存: {model_path} (及 {os.path.basename(pth_path)})")
    print(f"scaler 已保存: {scaler_path}")

    # ---------- 评估：11 缺失率 × 5 试验，-1 填充 ----------
    results = {rate: [] for rate in TEST_MISSING_RATES}
    for rate in TEST_MISSING_RATES:
        for trial in range(N_TRIALS):
            seed = SEED * 1000 + int(rate * 100) + trial
            X_test_miss = mask_feature_minus1(X_test_pp, pore_idx, rate, random_state=seed)
            y_pred = predict_lstm(model, X_test_miss)
            results[rate].append(compute_metrics(y_test, y_pred))

    summary = {}
    for rate in TEST_MISSING_RATES:
        m_list = results[rate]
        avg = {k: np.mean([m[k] for m in m_list]) for k in m_list[0]}
        std = {k: np.std([m[k] for m in m_list]) for k in m_list[0]}
        summary[rate] = {'avg': avg, 'std': std}

    # ---------- 打印性能表格 ----------
    print(f"\n----- {strategy_cn}：不同缺失率下测试集性能（均值±std） -----")
    print(f"{'缺失率':<8}{'MSE':<16}{'RMSE':<16}{'MAE':<16}{'R²':<16}{'MAPE':<16}")
    for rate in TEST_MISSING_RATES:
        s, sd = summary[rate]['avg'], summary[rate]['std']
        print(f"{rate:.1f}     {s['MSE']:.4f}±{sd['MSE']:.4f}  "
              f"{s['RMSE']:.4f}±{sd['RMSE']:.4f}  "
              f"{s['MAE']:.4f}±{sd['MAE']:.4f}  "
              f"{s['R²']:.4f}±{sd['R²']:.4f}  "
              f"{s['MAPE']:.2f}±{sd['MAPE']:.2f}%")

    # ---------- 保存 CSV ----------
    df_csv = pd.DataFrame([
        {'missing_rate': rate,
         **summary[rate]['avg'],
         **{k + '_std': summary[rate]['std'][k] for k in summary[rate]['avg']}}
        for rate in TEST_MISSING_RATES
    ])
    csv_path = os.path.join(output_dir, f'lstm_{strategy}_7feat_results.csv')
    df_csv.to_csv(csv_path, index=False)
    print(f"CSV 已保存: {csv_path}")

    # ---------- 绘图 ----------
    metrics_names = ['MSE', 'RMSE', 'MAE', 'R²', 'MAPE']
    plt.figure(figsize=(18, 12))
    for i, metric in enumerate(metrics_names, 1):
        plt.subplot(2, 3, i)
        means = [summary[r]['avg'][metric] for r in TEST_MISSING_RATES]
        stds = [summary[r]['std'][metric] for r in TEST_MISSING_RATES]
        plt.errorbar(TEST_MISSING_RATES, means, yerr=stds, marker='o', capsize=5,
                     label=strategy_cn)
        plt.xlabel('孔隙水压力比缺失比例')
        plt.ylabel(metric)
        plt.title(f'{metric} vs 缺失比例 ({strategy_cn})')
        plt.grid(True)
        plt.legend()
    plt.tight_layout()
    fig_path = os.path.join(output_dir, f'lstm_{strategy}_7feat_curves.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"曲线图已保存: {fig_path}")

    # ---------- experiment_info.txt（完整超参数记录） ----------
    info_path = os.path.join(output_dir, 'experiment_info.txt')
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write(f"实验名称: LSTM Experiment II-A - {strategy_cn}\n")
        f.write("=" * 60 + "\n")
        f.write(f"\n[1] 策略与训练数据\n")
        if strategy == 'standard':
            f.write(f"  策略: 标准训练（无缺失增强）\n")
            f.write(f"  训练数据: 干净样本 {X_tr.shape[0]} 条（无增强、无插补）\n")
        else:
            f.write(f"  策略: Mask-Aug（{N_AUG} 轮缺失增强）\n")
            f.write(f"  训练数据: 干净样本 {X_train_pp.shape[0]} 条 + {N_AUG} 份增强样本，"
                    f"共 {X_tr.shape[0]} 条\n")
            f.write(f"  每轮增强缺失比例: {aug_ratios}（范围 {AUG_RATIO_RANGE[0]}~{AUG_RATIO_RANGE[1]}，"
                    f"填充值 {FILL_VALUE}，种子 SEED*1000+i）\n")
        f.write(f"\n[2] 特征设置\n")
        f.write(f"  特征数: {len(feature_names)}（删除 Reinforcement Type，保留 Reinforcement Numeric）\n")
        f.write(f"  特征列表: {feature_names}\n")
        f.write(f"  目标变量: Factor of Safety (FS)\n")
        f.write(f"\n[3] 数据划分\n")
        f.write(f"  train/val/test = {N_TRAIN}/{N_VAL}/{N_TEST}, SEED={SEED}\n")
        f.write(f"  划分方式: train_test_split(test_size=3600, random_state={SEED}) 后 "
                f"train_test_split(test_size=1800, random_state={SEED})\n")
        f.write(f"\n[4] 预处理\n")
        f.write("  StandardScaler（仅训练集 fit；验证/测试集使用同一 scaler）\n")
        f.write(f"\n[5] 模型架构（与另一策略完全一致）\n")
        f.write(f"  LSTM: input_dim={X_tr.shape[1]}, hidden_dim={LSTM_PARAMS['hidden_dim']}, "
                f"num_layers={LSTM_PARAMS['num_layers']}, dropout={LSTM_PARAMS['dropout']}\n")
        f.write("  输出头: Linear(hidden_dim -> 1)，取最后时间步输出\n")
        f.write(f"  输入格式: (batch, seq_len=1, features)（单步回归）\n")
        f.write(f"\n[6] 训练超参数（与另一策略完全一致）\n")
        f.write(f"  优化器: Adam, lr = {LSTM_PARAMS['lr']}\n")
        f.write(f"  损失: MSELoss\n")
        f.write(f"  epochs = {LSTM_PARAMS['epochs']}, patience = {LSTM_PARAMS['patience']}（早停）\n")
        f.write(f"  batch_size = {LSTM_PARAMS['batch_size']}, seed = {LSTM_PARAMS['seed']}\n")
        f.write(f"  早停验证集: 干净 val 1800 条（与另一策略相同）\n")
        f.write(f"  学习率调度器: 不使用（ReduceLROnPlateau 已移除，保证超参集合与规范一致）\n")
        f.write(f"\n[7] 测试协议\n")
        f.write(f"  缺失特征: {pore_col}（标准化后置 -1）\n")
        f.write(f"  缺失率: 0.0 → 1.0 步长 0.1（{len(TEST_MISSING_RATES)} 梯度）× {N_TRIALS} 次试验\n")
        f.write(f"  试验种子: SEED*1000 + int(rate*100) + trial\n")
        f.write(f"\n[8] 评估指标: MSE / RMSE / MAE / R² / MAPE（均值 ± 标准差）\n")
        f.write(f"\n[9] 输出文件\n")
        f.write(f"  模型(joblib): {os.path.basename(model_path)}\n")
        f.write(f"  权重(pth): {os.path.basename(pth_path)}\n")
        f.write(f"  scaler: {os.path.basename(scaler_path)}\n")
        f.write(f"  CSV: {os.path.basename(csv_path)}\n")
        f.write(f"  曲线图: {os.path.basename(fig_path)}\n")
        f.write(f"  本文件: experiment_info.txt\n")
    print(f"实验信息已保存: {info_path}")
    return summary


# ================== 11. 主流程 ==================
def main():
    print("\n===== LSTM Experiment II-A 合并版：标准训练 vs Mask-Aug（7 特征） =====\n")

    data_path = 'processed_slope_stability_dataset.csv'
    if not os.path.exists(data_path):
        print(f"错误: 数据文件 {data_path} 不存在")
        return

    # 1. 加载 & 划分 & 预处理（两种策略共享同一份数据与 scaler）
    X, y, feature_names = load_data(data_path)
    pore_col = 'Pore Water Pressure Ratio'
    pore_idx = feature_names.index(pore_col)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    X_train_pp, X_val_pp, X_test_pp, scaler = preprocess(X_train, X_val, X_test)
    print(f"预处理完成: StandardScaler 仅训练集 fit，特征数 {X_train_pp.shape[1]}")

    # 2. 依次运行两种策略
    summary_std = run_experiment('standard', X_train_pp, X_val_pp, X_test_pp,
                                 y_train, y_val, y_test,
                                 feature_names, pore_idx, pore_col, scaler)
    summary_aug = run_experiment('maskaug', X_train_pp, X_val_pp, X_test_pp,
                                 y_train, y_val, y_test,
                                 feature_names, pore_idx, pore_col, scaler)

    # 3. 末尾对比汇总（便于快速检查两策略差异）
    print("\n" + "=" * 70)
    print("两种策略对比汇总（R² 与 RMSE，均值±std）")
    print("=" * 70)
    print(f"{'缺失率':<8}{'R² 标准':<16}{'R² MaskAug':<16}{'RMSE 标准':<16}{'RMSE MaskAug':<16}")
    for rate in TEST_MISSING_RATES:
        s_std = summary_std[rate]
        s_aug = summary_aug[rate]
        print(f"{rate:.1f}     "
              f"{s_std['avg']['R²']:.4f}±{s_std['std']['R²']:.4f}  "
              f"{s_aug['avg']['R²']:.4f}±{s_aug['std']['R²']:.4f}  "
              f"{s_std['avg']['RMSE']:.4f}±{s_std['std']['RMSE']:.4f}  "
              f"{s_aug['avg']['RMSE']:.4f}±{s_aug['std']['RMSE']:.4f}")

    print("\n===== 全部实验完成 =====")
    print(f"标准训练输出: {OUT_STANDARD}/")
    print(f"Mask-Aug 输出: {OUT_MASKAUG}/")


if __name__ == "__main__":
    main()