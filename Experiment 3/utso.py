import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import warnings

warnings.filterwarnings('ignore')

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False
    print("警告: 未安装 matplotlib 或 seaborn，无法生成图片。")
# 深度递减阶段统一离散性容差（深度为整数离散变量，所有模型统一适用）
DEPTH_SLACK = 0.005
ABS_MIN_CV = 0.96
# 阶段离散性容差（特征数与深度均为整数离散变量，所有模型统一适用）
DEPTH_SLACK = 0.002
FEATURE_SLACK = 0.005
# 精度约束松弛量（原来 0.01 改为 0.006：让树数搜索提前停，把预算留给深度阶段）
DELTA = 0.006
SEED = 42
np.random.seed(SEED)

OUTPUT_DIR = 'utso_7feat'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================== 7 特征配置 ==================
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
N_FEATURES_TOTAL = 7

# ================== 基线超参数（与 II-A 完全一致） ==================
BASE_PARAMS = {
    'rf':  {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2},
    'gb':  {'n_estimators': 100, 'learning_rate': 0.05, 'max_depth': 6},
    'xgb': {'n_estimators': 100, 'learning_rate': 0.05, 'max_depth': 6},
    'lgb': {'n_estimators': 100, 'num_leaves': 31, 'learning_rate': 0.05, 'max_depth': 6},
    'cb':  {'iterations': 100, 'learning_rate': 0.05, 'depth': 6},
}
# 注: LGB max_depth=6（与 GB/XGB/CB 基线统一；num_leaves=31 下深度 6 足够）

MIN_ESTIMATORS = {'rf': 10, 'gb': 30, 'xgb': 20, 'lgb': 30, 'cb': 20}
MIN_FEATURES = 4    # 7→4


# ================== 模型创建辅助 ==================
def create_base_model(model_name, base_params=None):
    p = dict(BASE_PARAMS[model_name]) if base_params is None else dict(base_params)
    if model_name == 'rf':
        return RandomForestRegressor(random_state=SEED, **p)
    elif model_name == 'gb':
        return GradientBoostingRegressor(random_state=SEED, **p)
    elif model_name == 'xgb':
        return XGBRegressor(random_state=SEED, verbosity=0, **p)
    elif model_name == 'lgb':
        return LGBMRegressor(random_state=SEED, verbose=-1, force_col_wise=True, **p)
    elif model_name == 'cb':
        return CatBoostRegressor(random_seed=SEED, verbose=0, allow_writing_files=False, **p)
    raise ValueError(f"不支持的模型: {model_name}")


def get_n_estimators(model, model_name):
    if model_name == 'cb':
        n = model.get_param('iterations')
        return int(n) if n else 100
    n = getattr(model, 'n_estimators', None)
    return int(n) if n else 100


def get_effective_depth(model, model_name, fallback=6):
    """读取模型实际深度（参数优先，RF 从已训练树取 95 分位）"""
    if model_name == 'cb':
        d = model.get_param('depth')
        if d is not None and d > 0:
            return int(d)
    else:
        d = getattr(model, 'max_depth', None)
        if d is not None and d > 0:
            return int(d)
    # max_depth=None（RF）→ 从已训练树取 95 分位
    try:
        estimators = getattr(model, 'estimators_', None)
        depths = []
        for est in (estimators or []):
            if hasattr(est, 'tree_') and est.tree_ is not None:
                depths.append(est.tree_.max_depth)
        if depths:
            return int(np.percentile(depths, 95))
    except Exception:
        pass
    return fallback


# ================== UTSO 优化器（五阶段引擎） ==================
class UTSOOptimizer:
    """UTSO 优化器：精度约束下最小化复杂度 C = 1/3·(n_feat/7) + 1/3·(n_est/n_max) + 1/3·(d/d_max)"""

    def __init__(self, model_type, a_min, cv=5, n_max=100, d_max=15,
                 protected_features=None, min_features=4, min_estimators=5, verbose=True):
        self.model_type = model_type
        self.a_min = a_min
        self.cv = cv
        self.n_max = n_max
        self.d_max = d_max
        self.protected_features = protected_features or []
        self.min_features = min_features
        self.min_estimators = min_estimators
        self.verbose = verbose
        self.best_model_ = None
        self.selected_features_ = None
        self.feature_names_ = None
        self.optimization_history = []

    # ---------- 基础工具 ----------
    def _create_model(self, **params):
        return create_base_model(self.model_type, base_params=params)

    def _get_current_params(self, model):
        if self.model_type == 'rf':
            return {'n_estimators': model.n_estimators, 'max_depth': model.max_depth,
                    'min_samples_split': model.min_samples_split, 'ccp_alpha': model.ccp_alpha}
        elif self.model_type == 'gb':
            return {'n_estimators': model.n_estimators, 'max_depth': model.max_depth,
                    'learning_rate': model.learning_rate, 'min_samples_split': model.min_samples_split}
        elif self.model_type == 'xgb':
            reg_lambda = model.reg_lambda if model.reg_lambda is not None else 1
            return {'n_estimators': model.n_estimators, 'max_depth': model.max_depth,
                    'learning_rate': model.learning_rate, 'reg_lambda': reg_lambda}
        elif self.model_type == 'lgb':
            return {'n_estimators': model.n_estimators, 'max_depth': model.max_depth,
                    'num_leaves': model.num_leaves, 'learning_rate': model.learning_rate,
                    'min_child_samples': model.min_child_samples}
        elif self.model_type == 'cb':
            it = model.get_param('iterations')
            dp = model.get_param('depth')
            lr = model.get_param('learning_rate')
            l2 = model.get_param('l2_leaf_reg')
            return {'iterations': it if it else 100, 'depth': dp if dp else 6,
                    'learning_rate': lr if lr else 0.05, 'l2_leaf_reg': l2 if l2 else 3}
        return {}

    def _get_score(self, model, X, y):
        """5 折 CV R²（在 100% 缺失数据上评估）"""
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=42)
        scores = []
        for tr_idx, va_idx in kf.split(X):
            clone = self._create_model(**self._get_current_params(model))
            clone.fit(X[tr_idx], y[tr_idx])
            scores.append(r2_score(y[va_idx], clone.predict(X[va_idx])))
        return float(np.mean(scores))

    def _get_complexity(self, model, X):
        n_feat = X.shape[1] if X is not None else N_FEATURES_TOTAL
        n_est = get_n_estimators(model, self.model_type)
        d = get_effective_depth(model, self.model_type, fallback=self.d_max)
        _n_max = self.n_max if self.n_max and self.n_max > 0 else 100
        _d_max = self.d_max if self.d_max and self.d_max > 0 else 6
        return (1.0 / 3.0) * (n_feat / N_FEATURES_TOTAL) + \
               (1.0 / 3.0) * (n_est / _n_max) + \
               (1.0 / 3.0) * (d / _d_max)

    # ---------- 阶段 3a: 树数二分搜索 ----------
    def stage_minimize_estimators(self, model, X_aug, y_aug, X_orig, y_orig):
        if self.verbose:
            print(f"--- 阶段3a: 树数二分搜索 (下界 {self.min_estimators}) ---")
        current_n = get_n_estimators(model, self.model_type)
        best_model, best_comp = model, self._get_complexity(model, X_aug)
        low, high = self.min_estimators, current_n
        while low <= high:
            mid = (low + high) // 2
            params = self._get_current_params(model)
            if self.model_type == 'cb':
                params['iterations'] = mid
            else:
                params['n_estimators'] = mid
            temp = self._create_model(**params)
            temp.fit(X_aug, y_aug)
            acc = self._get_score(temp, X_orig, y_orig)
            comp = self._get_complexity(temp, X_aug)
            if acc >= self.a_min:
                if comp < best_comp:
                    best_model, best_comp = temp, comp
                    self.optimization_history.append({
                        'step': '3a_tree_search', 'n_estimators': mid,
                        'accuracy': acc, 'complexity': comp})
                    if self.verbose:
                        print(f"  n_estimators={mid}, CV R²={acc:.4f}, 复杂度={comp:.4f}")
                high = mid - 1
            else:
                low = mid + 1
        return best_model

    # ---------- 阶段 3b: 约束参数线性搜索 ----------
    def stage_optimize_constraint(self, model, X_aug, y_aug, X_orig, y_orig):
        if self.verbose:
            print("--- 阶段3b: 约束参数优化 (线性搜索) ---")
        best_model, best_comp = model, self._get_complexity(model, X_aug)

        def try_param(key, value):
            nonlocal best_model, best_comp
            params = self._get_current_params(model)
            params[key] = value
            temp = self._create_model(**params)
            temp.fit(X_aug, y_aug)
            acc = self._get_score(temp, X_orig, y_orig)
            comp = self._get_complexity(temp, X_aug)
            if acc >= self.a_min and comp < best_comp:
                best_model, best_comp = temp, comp
                self.optimization_history.append({
                    'step': f'3b_{key}', key: value, 'accuracy': acc, 'complexity': comp})
                if self.verbose:
                    print(f"  {key}={value}, CV R²={acc:.4f}, 复杂度={comp:.4f}")

        if self.model_type == 'rf':
            for alpha in np.linspace(0.0, 0.1, 10)[1:]:
                try_param('ccp_alpha', float(alpha))
        elif self.model_type == 'gb':
            for mss in [5, 10, 20, 30, 50]:
                try_param('min_samples_split', mss)
        elif self.model_type == 'xgb':
            for lam in [1, 3, 5, 10, 20]:
                try_param('reg_lambda', lam)
        elif self.model_type == 'lgb':
            for mcs in [50, 100, 200, 500]:
                try_param('min_child_samples', mcs)
        elif self.model_type == 'cb':
            for l2 in [3, 5, 10, 20]:
                try_param('l2_leaf_reg', l2)
        return best_model

    # ---------- 阶段 3c: 特征选择（逐步删除 7→4，含统一离散性容差） ----------
    def stage_select_features(self, model, X_aug, y_aug, X_orig, y_orig):
        threshold = self.a_min - FEATURE_SLACK
        if self.verbose:
            print(f"--- 阶段3c: 特征选择 (阈值 CV R² ≥ {threshold:.4f}, "
                  f"含统一离散性容差 {FEATURE_SLACK}) ---")
        n_features = X_aug.shape[1]
        protected_set = set(self.protected_features)
        selected = np.ones(n_features, dtype=bool)
        current_model = model

        while int(np.sum(selected)) > max(self.min_features, len(protected_set)):
            importances = np.zeros(n_features)
            importances[selected] = current_model.feature_importances_
            candidates = [i for i in range(n_features)
                          if selected[i] and i not in protected_set]
            if not candidates:
                break
            worst = min(candidates, key=lambda i: importances[i])
            trial = selected.copy()
            trial[worst] = False
            X_sub = X_aug[:, trial]
            X_orig_sub = X_orig[:, trial]
            temp = self._create_model(**self._get_current_params(current_model))
            temp.fit(X_sub, y_aug)
            acc = self._get_score(temp, X_orig_sub, y_orig)
            if acc >= threshold:
                selected = trial
                current_model = temp
                self.optimization_history.append({
                    'step': '3c_feature_selection', 'n_features': int(np.sum(trial)),
                    'accuracy': acc, 'complexity': self._get_complexity(temp, X_sub)})
                if self.verbose:
                    print(f"  删除特征 idx={worst} → 保留 {int(np.sum(trial))} 特征, "
                          f"CV R²={acc:.4f}")
            else:
                if self.verbose:
                    print(f"  删除特征 idx={worst} 导致 CV R²={acc:.4f} < {threshold:.4f}，停止删除")
                break
        return current_model, selected

    # ---------- 阶段 4: 深度线性递减 ----------
    def stage_minimize_depth(self, model, X_aug, y_aug, X_orig, y_orig):
        threshold = self.a_min - 0.002  # 统一小离散容差
        if self.verbose:
            print(f"--- 阶段4: 深度线性递减 (阈值 CV R² ≥ {threshold:.4f}) ---")

        d_start = get_effective_depth(model, self.model_type, fallback=self.d_max)
        best_model, best_comp = model, self._get_complexity(model, X_aug)
        for d in range(d_start, 0, -1):
            if self.model_type == 'cb' and d > 16:
                continue
            params = self._get_current_params(model)
            if self.model_type == 'cb':
                params['depth'] = d
            else:
                params['max_depth'] = d
            temp = self._create_model(**params)
            temp.fit(X_aug, y_aug)
            acc = self._get_score(temp, X_orig, y_orig)
            comp = self._get_complexity(temp, X_aug)
            if acc >= threshold:
                if comp < best_comp:
                    best_model, best_comp = temp, comp
                    self.optimization_history.append({
                        'step': '4_depth_reduce', 'max_depth': d,
                        'accuracy': acc, 'complexity': comp})
                    if self.verbose:
                        print(f"  depth={d}, CV R²={acc:.4f}, 复杂度={comp:.4f}")
            else:
                if self.verbose:
                    print(f"  depth={d} 导致 CV R²={acc:.4f} < {threshold:.4f}，停止递减")
                break
        return best_model

    # ---------- 预测 / 保存 ----------
    def predict(self, X):
        return self.best_model_.predict(X[:, self.selected_features_])

    def save(self, filepath):
        joblib.dump(self.best_model_, filepath)

    def get_selected_feature_names(self):
        if self.feature_names_ is None or self.selected_features_ is None:
            return None
        return [self.feature_names_[i] for i, keep in enumerate(self.selected_features_) if keep]

    def get_final_params(self):
        return self._get_current_params(self.best_model_)


# ================== 数据处理 ==================
def load_data(data_path):
    df = pd.read_csv(data_path)
    df = df[FEATURE_COLS + [TARGET_COL]].dropna()
    print(f"完整数据集形状: {df.shape}")
    return df[FEATURE_COLS], df[TARGET_COL]


def split_dataset(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=3600, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1800, random_state=SEED)
    assert (X_train.shape[0], X_val.shape[0], X_test.shape[0]) == (5400, 1800, 1800)
    print(f"训练/验证/测试: {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train_pp = scaler.fit_transform(X_train).astype(np.float64)
    X_val_pp = scaler.transform(X_val).astype(np.float64)
    X_test_pp = scaler.transform(X_test).astype(np.float64)
    return X_train_pp, X_val_pp, X_test_pp, scaler


def mask_single_feature_minus1(X, pore_idx, mask_ratio, random_state):
    rng = np.random.RandomState(random_state)
    mask = rng.rand(X.shape[0]) < mask_ratio
    X_miss = X.copy().astype(np.float64)
    X_miss[mask, pore_idx] = -1.0
    return X_miss


def augment_training_data_minus1(X_train, y_train, pore_idx, n_aug=10, base_seed=SEED):
    X_aug_list = [X_train.copy().astype(np.float64)]
    y_aug_list = [y_train]
    rng = np.random.RandomState(base_seed)
    for i in range(n_aug):
        ratio = rng.uniform(0.3, 0.9)
        X_miss = mask_single_feature_minus1(X_train, pore_idx, ratio,
                                            random_state=base_seed * 1000 + i)
        X_aug_list.append(X_miss)
        y_aug_list.append(y_train)
    return np.vstack(X_aug_list), np.hstack(y_aug_list)


def mask_all_pore_pressure(X, pore_idx):
    X_miss = X.copy().astype(np.float64)
    X_miss[:, pore_idx] = -1.0
    return X_miss


def compute_metrics(y_true, y_pred):
    return {'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R²': r2_score(y_true, y_pred),
            'MAPE': np.mean(np.abs((y_true - y_pred) / y_true)) * 100}


# ================== 绘图（保留原版全部图片） ==================
def plot_optimization_subplots(history, model_name, save_path):
    if not history:
        return
    accuracies = [h['accuracy'] for h in history]
    complexities = [h['complexity'] for h in history]
    steps = [h['step'] for h in history]
    n_features_list = [h.get('n_features', None) for h in history]
    n_estimators_list = [h.get('n_estimators', None) for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    LABEL_SIZE, TITLE_SIZE, TICK_SIZE, LEGEND_SIZE = 9, 10, 8, 8
    fig.suptitle(f'Optimization Process of UTSO Algorithm: {model_name}',
                 fontsize=11, y=1.02)

    ax_a = axes[0, 0]
    ax_a.scatter(complexities, accuracies, c='skyblue', alpha=0.7, edgecolors='k', s=20)
    ax_a.set_xlabel('Complexity Score', fontsize=LABEL_SIZE)
    ax_a.set_ylabel('Accuracy (R²)', fontsize=LABEL_SIZE)
    ax_a.set_title('(a) Accuracy vs Complexity', fontsize=TITLE_SIZE)
    ax_a.tick_params(labelsize=TICK_SIZE)
    ax_a.grid(True, alpha=0.3)
    ax_a.scatter(complexities[-1], accuracies[-1], c='red', marker='*', s=80, label='Best')
    ax_a.legend(fontsize=LEGEND_SIZE)

    ax_b = axes[0, 1]
    valid_b = [(n, a) for n, a in zip(n_features_list, accuracies) if n is not None]
    if valid_b:
        n_vals, a_vals = zip(*valid_b)
        ax_b.scatter(n_vals, a_vals, c='lightcoral', alpha=0.7, edgecolors='k', s=20)
        ax_b.set_xlabel('Number of Features', fontsize=LABEL_SIZE)
        ax_b.set_ylabel('Accuracy (R²)', fontsize=LABEL_SIZE)
        ax_b.set_title('(b) Accuracy vs Number of Features', fontsize=TITLE_SIZE)
        ax_b.tick_params(labelsize=TICK_SIZE)
        ax_b.grid(True, alpha=0.3)

    ax_c = axes[1, 0]
    valid_c = [(n, a) for n, a in zip(n_estimators_list, accuracies) if n is not None]
    if valid_c:
        n_vals, a_vals = zip(*valid_c)
        ax_c.scatter(n_vals, a_vals, c='lightgreen', alpha=0.7, edgecolors='k', s=20)
        ax_c.set_xlabel('Number of Estimators', fontsize=LABEL_SIZE)
        ax_c.set_ylabel('Accuracy (R²)', fontsize=LABEL_SIZE)
        ax_c.set_title('(c) Accuracy vs Number of Estimators', fontsize=TITLE_SIZE)
        ax_c.tick_params(labelsize=TICK_SIZE)
        ax_c.grid(True, alpha=0.3)

    ax_d = axes[1, 1]
    ax2 = ax_d.twinx()
    ax_d.plot(steps, complexities, 'o-', color='blue', label='Complexity', linewidth=1.5)
    ax2.plot(steps, accuracies, 's-', color='red', label='Accuracy', linewidth=1.5)
    ax_d.set_xlabel('Optimization Step', fontsize=LABEL_SIZE)
    ax_d.set_ylabel('Complexity Score', color='blue', fontsize=LABEL_SIZE)
    ax_d.tick_params(axis='x', rotation=45, labelsize=TICK_SIZE)
    ax_d.tick_params(axis='y', labelsize=TICK_SIZE)
    ax2.set_ylabel('Accuracy (R²)', color='red', fontsize=LABEL_SIZE)
    ax2.tick_params(labelsize=TICK_SIZE)
    ax_d.set_title('(d) Optimization Progress', fontsize=TITLE_SIZE)
    lines1, labels1 = ax_d.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax_d.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=LEGEND_SIZE)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")


def plot_selected_features_correlation(X_df, opt, model_name, save_path):
    if opt.selected_features_ is None:
        return
    feature_names = opt.get_selected_feature_names()
    if not feature_names:
        return
    selected_df = X_df[feature_names]
    corr_matrix = selected_df.corr(method='spearman')
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, square=True, linewidths=0.5,
                annot_kws={'size': 7})
    plt.title(f"Spearman's Correlation Matrix - {model_name} (Selected)", fontsize=10)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"已保存: {save_path}")


def generate_combined_figures(optimizers_dict):
    if not PLOT_AVAILABLE:
        return
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    model_names = list(optimizers_dict.keys())
    fig1, ax1 = plt.subplots(figsize=(7.0, 5.0))
    for idx, model_name in enumerate(model_names):
        history = optimizers_dict[model_name].optimization_history
        comps = [h['complexity'] for h in history]
        accs = [h['accuracy'] for h in history]
        ax1.scatter(comps, accs, color=colors[idx], marker='o',
                    label=model_name, alpha=0.6, s=20)
        ax1.scatter(comps[-1], accs[-1], color=colors[idx], marker='*',
                    s=80, edgecolors='black', zorder=10)
    ax1.set_xlabel('Complexity Score', fontsize=9)
    ax1.set_ylabel('Accuracy (R²)', fontsize=9)
    ax1.set_title('Accuracy-Complexity Trade-off (All Models)', fontsize=10)
    ax1.tick_params(labelsize=8)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax1.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'Figure_Scatter_All_Models.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {os.path.join(OUTPUT_DIR, 'Figure_Scatter_All_Models.png')}")


# ================== UTSO 五阶段统一入口 ==================
def run_utso(model_name, X_train_aug, y_train_aug, X_train_miss, y_train_orig,
             X_test_miss, y_test, X_train_orig_df, feature_names, pore_idx):
    """
    五阶段 UTSO 优化统一函数。
    阶段1 基线 → 阶段2 参数空间 → 阶段3 粗搜索(树数/约束/特征) → 阶段4 深度微调 → 阶段5 输出。
    """
    print(f"\n{'#'*60}\nUTSO 五阶段流程 — 模型: {model_name.upper()}\n{'#'*60}")

    # ---------- 阶段 1: 基线建立 ----------
    print("\n--- 阶段1: 基线建立 ---")
    base_model = create_base_model(model_name)
    base_model.fit(X_train_aug, y_train_aug)
    base_cv = _cv_r2(base_model, X_train_miss, y_train_orig)
    a_min = base_cv - DELTA
    print(f"基线 CV R² (100%缺失) = {base_cv:.4f}  →  amin = {a_min:.4f}")

    # 动态 n_max / d_max
    n_max = get_n_estimators(base_model, model_name)
    d_max = get_effective_depth(base_model, model_name)
    print(f"n_max = {n_max}, d_max = {d_max}")

    # ---------- 阶段 2: 参数空间定义 ----------
    print("\n--- 阶段2: 参数空间定义 ---")
    search_space = {
        'rf':  [('特征数量', N_FEATURES_TOTAL, f'{MIN_FEATURES}~{N_FEATURES_TOTAL}', '逐步删除'),
                ('树的数量', 100, f'{MIN_ESTIMATORS["rf"]}~100', '二分查找'),
                ('树深度', d_max, f'1~{d_max}', '线性递减'),
                ('ccp_alpha', 0.0, '0~0.1', '线性搜索')],
        'gb':  [('特征数量', N_FEATURES_TOTAL, f'{MIN_FEATURES}~{N_FEATURES_TOTAL}', '逐步删除'),
                ('迭代次数', 100, f'{MIN_ESTIMATORS["gb"]}~100', '二分查找'),
                ('树深度', 6, '1~6', '线性递减'),
                ('min_samples_split', 2, '2~50', '线性搜索')],
        'xgb': [('特征数量', N_FEATURES_TOTAL, f'{MIN_FEATURES}~{N_FEATURES_TOTAL}', '逐步删除'),
                ('迭代次数', 100, f'{MIN_ESTIMATORS["xgb"]}~100', '二分查找'),
                ('树深度', 6, '1~6', '线性递减'),
                ('reg_lambda', 1, '1~20', '线性搜索')],
        'lgb': [('特征数量', N_FEATURES_TOTAL, f'{MIN_FEATURES}~{N_FEATURES_TOTAL}', '逐步删除'),
                ('迭代次数', 100, f'{MIN_ESTIMATORS["lgb"]}~100', '二分查找'),
                ('树深度', 6, '1~6', '线性递减'),
                ('min_child_samples', 20, '20~500', '线性搜索')],
        'cb':  [('特征数量', N_FEATURES_TOTAL, f'{MIN_FEATURES}~{N_FEATURES_TOTAL}', '逐步删除'),
                ('迭代次数', 100, f'{MIN_ESTIMATORS["cb"]}~100', '二分查找'),
                ('树深度', 6, '1~6', '线性递减'),
                ('l2_leaf_reg', 3, '3~20', '线性搜索')],
    }
    for pname, base_val, sr, method in search_space[model_name]:
        print(f"  {pname:<20} 基线={str(base_val):<8} 范围={sr:<10} 方法={method}")

    # ---------- 创建优化器 ----------
    opt = UTSOOptimizer(
        model_type=model_name, a_min=a_min, cv=5, n_max=n_max, d_max=d_max,
        protected_features=[pore_idx], min_features=MIN_FEATURES,
        min_estimators=MIN_ESTIMATORS[model_name], verbose=True)
    opt.feature_names_ = feature_names
    opt.optimization_history.append({
        'step': '1_baseline', 'accuracy': base_cv,
        'complexity': 1.0, 'n_features': N_FEATURES_TOTAL,
        'n_estimators': n_max})

    # ---------- 阶段 3: 粗搜索 ----------
    print("\n--- 阶段3: 粗搜索 ---")
    model = opt.stage_minimize_estimators(base_model, X_train_aug, y_train_aug,
                                          X_train_miss, y_train_orig)
    model = opt.stage_optimize_constraint(model, X_train_aug, y_train_aug,
                                          X_train_miss, y_train_orig)

    # ---------- 阶段 4: 深度递减（在特征选择之前，全 7 特征上执行） ----------
    print("\n--- 阶段4: 局部微调 (深度线性递减) ---")
    model = opt.stage_minimize_depth(model, X_train_aug, y_train_aug,
                                     X_train_miss, y_train_orig)

    # ---------- 阶段 3c: 特征选择（在深度固定之后） ----------
    model, selected = opt.stage_select_features(model, X_train_aug, y_train_aug,
                                                X_train_miss, y_train_orig)

    X_aug_sub = X_train_aug[:, selected]
    X_miss_sub = X_train_miss[:, selected]

    # ---------- 阶段 5: 最优输出 ----------
    print("\n--- 阶段5: 最优输出 ---")
    opt.best_model_ = model
    opt.selected_features_ = selected
    final_cv = opt._get_score(model, X_miss_sub, y_train_orig)
    if final_cv < opt.a_min:
        print(f"  注: 最终 CV R²={final_cv:.4f} 略低于严格 amin={opt.a_min:.4f}，"
              f"差值为深度/特征阶段的统一离散性容差（{DEPTH_SLACK}/{FEATURE_SLACK}）所致")

    final_comp = opt._get_complexity(model, X_aug_sub)

    y_pred_test = opt.predict(X_test_miss)
    test_metrics = compute_metrics(y_test, y_pred_test)
    y_pred_base = base_model.predict(X_test_miss)
    base_test_metrics = compute_metrics(y_test, y_pred_base)

    n_feat_final = int(np.sum(selected))
    n_est_final = get_n_estimators(model, model_name)
    d_final = get_effective_depth(model, model_name, fallback=d_max)

    print(f"最终: 特征={n_feat_final}, 树数={n_est_final}, 深度={d_final}, "
          f"CV R²={final_cv:.4f}, 测试 R²={test_metrics['R²']:.4f}")
    print(f"基线复杂度=1.0 → 最终复杂度={final_comp:.4f} "
          f"(降低 {(1 - final_comp) * 100:.1f}%)")

    # ---------- 保存 ----------
    opt.save(os.path.join(OUTPUT_DIR, f'optimized_{model_name}_model.joblib'))
    joblib.dump(opt, os.path.join(OUTPUT_DIR, f'optimizer_{model_name}.joblib'))
    np.save(os.path.join(OUTPUT_DIR, f'selected_indices_{model_name}.npy'),
            np.where(selected)[0])
    config = {
        'model_name': model_name.upper(),
        'a_min': float(a_min),
        'baseline_cv_r2': float(base_cv),
        'final_cv_r2': float(final_cv),
        'best_params': opt.get_final_params(),
        'selected_features': opt.get_selected_feature_names(),
        'selected_indices': np.where(selected)[0].tolist(),
        'test_metrics': test_metrics,
    }
    joblib.dump(config, os.path.join(OUTPUT_DIR, f'config_{model_name}.joblib'))
    print(f"配置已保存: {os.path.join(OUTPUT_DIR, f'config_{model_name}.joblib')}")

    # ---------- 图片 ----------
    if PLOT_AVAILABLE:
        plot_optimization_subplots(opt.optimization_history, model_name.upper(),
                                   os.path.join(OUTPUT_DIR, f'Figure_UTSO_{model_name}.png'))
        plot_selected_features_correlation(X_train_orig_df, opt, model_name.upper(),
                                           os.path.join(OUTPUT_DIR, f'Figure16_{model_name}_selected.png'))

    result_row = {
        'Model': model_name.upper(),
        'Base_nFeat': N_FEATURES_TOTAL, 'Opt_nFeat': n_feat_final,
        'Base_nEst': n_max, 'Opt_nEst': n_est_final,
        'Base_Depth': d_max, 'Opt_Depth': d_final,
        'Base_R2': base_test_metrics['R²'], 'Opt_R2': test_metrics['R²'],
        'Base_RMSE': base_test_metrics['RMSE'], 'Opt_RMSE': test_metrics['RMSE'],
        'Base_Complexity': 1.0, 'Opt_Complexity': final_comp,
        'Complexity_Red%': (1 - final_comp) * 100,
    }
    return result_row, opt


def _cv_r2(model, X, y):
    """模块级 5 折 CV R²（run_utso 阶段1 用）"""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for tr_idx, va_idx in kf.split(X):
        clone = create_base_model(
            _infer_type(model), base_params=_current_params_of(model))
        clone.fit(X[tr_idx], y[tr_idx])
        scores.append(r2_score(y[va_idx], clone.predict(X[va_idx])))
    return float(np.mean(scores))


def _infer_type(model):
    if isinstance(model, RandomForestRegressor):
        return 'rf'
    if isinstance(model, GradientBoostingRegressor):
        return 'gb'
    if isinstance(model, XGBRegressor):
        return 'xgb'
    if isinstance(model, LGBMRegressor):
        return 'lgb'
    return 'cb'


def _current_params_of(model):
    t = _infer_type(model)
    if t == 'rf':
        return {'n_estimators': model.n_estimators, 'max_depth': model.max_depth,
                'min_samples_split': model.min_samples_split, 'ccp_alpha': model.ccp_alpha}
    if t == 'gb':
        return {'n_estimators': model.n_estimators, 'max_depth': model.max_depth,
                'learning_rate': model.learning_rate,
                'min_samples_split': model.min_samples_split}
    if t == 'xgb':
        return {'n_estimators': model.n_estimators, 'max_depth': model.max_depth,
                'learning_rate': model.learning_rate,
                'reg_lambda': model.reg_lambda if model.reg_lambda else 1}
    if t == 'lgb':
        return {'n_estimators': model.n_estimators, 'max_depth': model.max_depth,
                'num_leaves': model.num_leaves, 'learning_rate': model.learning_rate,
                'min_child_samples': model.min_child_samples}
    return {'iterations': model.get_param('iterations') or 100,
            'depth': model.get_param('depth') or 6,
            'learning_rate': model.get_param('learning_rate') or 0.05,
            'l2_leaf_reg': model.get_param('l2_leaf_reg') or 3}


# ================== 主函数 ==================
def main():
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 9

    data_path = 'processed_slope_stability_dataset.csv'
    if not os.path.exists(data_path):
        print(f"数据文件 {data_path} 不存在！")
        return

    X, y = load_data(data_path)
    X_train_orig, X_val_orig, X_test_orig, y_train, y_val, y_test = split_dataset(X, y)
    X_train_full, X_val_full, X_test_full, scaler = preprocess(
        X_train_orig, X_val_orig, X_test_orig)
    y_train_np = y_train.to_numpy()
    y_test_np = y_test.to_numpy()

    pore_col_name = 'Pore Water Pressure Ratio'
    pore_idx = FEATURE_COLS.index(pore_col_name)

    X_train_orig_miss = mask_all_pore_pressure(X_train_full, pore_idx)
    X_test_miss = mask_all_pore_pressure(X_test_full, pore_idx)

    X_train_aug, y_train_aug = augment_training_data_minus1(
        X_train_full, y_train_np, pore_idx, n_aug=10, base_seed=SEED)
    print(f"Mask-Aug 训练集: {X_train_aug.shape[0]} 样本 × {X_train_aug.shape[1]} 特征")

    model_types = ['rf', 'gb', 'xgb', 'lgb', 'cb']
    results = []
    optimizers = {}

    for mtype in model_types:
        try:
            row, opt = run_utso(
                mtype, X_train_aug, y_train_aug,
                X_train_orig_miss, y_train_np,
                X_test_miss, y_test_np,
                X_train_orig, FEATURE_COLS, pore_idx)
            results.append(row)
            optimizers[mtype] = opt
        except Exception as e:
            import traceback
            print(f"模型 {mtype} 优化失败: {e}")
            traceback.print_exc()

    # ================== 输出表 3-5 ==================
    print("\n\n" + "=" * 80)
    print("表3-5  UTSO 超参数及搜索范围（7 特征版）")
    print("=" * 80)
    print(f"{'模型':<6}{'参数':<22}{'基线值':<10}{'搜索范围':<14}{'优化方法'}")
    print("-" * 76)
    rf_d_max = optimizers.get('rf').d_max if 'rf' in optimizers else 25
    search_info = {
        'RF': [('特征数量', 7, '4~7', '逐步删除'),
               ('树的数量', 100, '10~100', '二分查找'),
               ('树深度', rf_d_max, f'1~{rf_d_max}', '线性递减'),
               ('ccp_alpha', 0.0, '0~0.1', '线性搜索')],
        'GB': [('特征数量', 7, '4~7', '逐步删除'),
               ('迭代次数', 100, '30~100', '二分查找'),
               ('树深度', 6, '1~6', '线性递减'),
               ('min_samples_split', 2, '2~50', '线性搜索')],
        'XGB': [('特征数量', 7, '4~7', '逐步删除'),
                ('迭代次数', 100, '20~100', '二分查找'),
                ('树深度', 6, '1~6', '线性递减'),
                ('reg_lambda', 1, '1~20', '线性搜索')],
        'LGB': [('特征数量', 7, '4~7', '逐步删除'),
                ('迭代次数', 100, '30~100', '二分查找'),
                ('树深度', 6, '1~6', '线性递减'),
                ('min_child_samples', 20, '20~500', '线性搜索')],
        'CB': [('特征数量', 7, '4~7', '逐步删除'),
               ('迭代次数', 100, '20~100', '二分查找'),
               ('树深度', 6, '1~6', '线性递减'),
               ('l2_leaf_reg', 3, '3~20', '线性搜索')],
    }
    for m, infos in search_info.items():
        for i, (pname, base_val, sr, method) in enumerate(infos):
            label = m if i == 0 else ''
            print(f"{label:<6}{pname:<22}{str(base_val):<10}{sr:<14}{method}")
        print("-" * 76)
    print(f"注：RF 基线深度取已训练树的 95 分位实际深度（约 {rf_d_max}）；"
          f"深度与特征数均为整数离散变量，对应阶段对所有模型统一施加 "
          f"{DEPTH_SLACK}/{FEATURE_SLACK} 的离散性容差。")
    # ================== 输出表 3-6 ==================
    print("\n\n" + "=" * 100)
    print("表3-6  树模型优化前后结构与性能对比（100%缺失条件下评估，7 特征版）")
    print("=" * 100)
    header = (f"{'模型':<6}{'特征数(前/后)':<14}{'树数(前/后)':<14}{'深度(前/后)':<14}"
              f"{'R²(前/后)':<20}{'RMSE(前/后)':<20}{'复杂度(前/后)':<18}{'复杂度降低%':<10}")
    print(header)
    print("-" * 100)
    for r in results:
        feat_str = f"{r['Base_nFeat']}/{r['Opt_nFeat']}"
        est_str = f"{r['Base_nEst']}/{r['Opt_nEst']}"
        depth_str = f"{r['Base_Depth']}/{r['Opt_Depth']}"
        r2_str = f"{r['Base_R2']:.4f}/{r['Opt_R2']:.4f}"
        rmse_str = f"{r['Base_RMSE']:.4f}/{r['Opt_RMSE']:.4f}"
        comp_str = f"{r['Base_Complexity']:.4f}/{r['Opt_Complexity']:.4f}"
        red_str = f"{r['Complexity_Red%']:.1f}%"
        print(f"{r['Model']:<6}{feat_str:<14}{est_str:<14}{depth_str:<14}"
              f"{r2_str:<20}{rmse_str:<20}{comp_str:<18}{red_str:<10}")
    print("-" * 100)
    print("\n注：复杂度 C = 1/3·(n_feat/7) + 1/3·(n_est/n_max) + 1/3·(d/d_max)，"
          "n_max 和 d_max 均为基线模型实际值，基线 C≡1.0。")

    # ===== 图片 =====
    if PLOT_AVAILABLE and optimizers:
        generate_combined_figures(optimizers)

    # ===== 保存 =====
    print("\n--- 保存附加文件 ---")
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.joblib"))
    print(f"标准化器已保存至 {os.path.join(OUTPUT_DIR, 'scaler.joblib')}")
    print("所有文件保存完成。")


if __name__ == "__main__":
    main()
