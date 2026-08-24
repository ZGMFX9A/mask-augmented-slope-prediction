import json, joblib, numpy as np, sys, os, tempfile

OUT_DIR = 'esp32_deploy_7feat'


def extract_number(val):
    if isinstance(val, (float, int)):
        return float(val)
    if isinstance(val, (list, tuple)):
        return extract_number(val[0]) if val else 0.0
    if isinstance(val, str):
        try:
            return float(val)
        except Exception:
            return 0.0
    return 0.0


def get_scale_and_bias(mj):
    sb = mj.get('scale_and_bias')
    if sb is None:
        return 1.0, 0.0
    scale, bias = 1.0, 0.0
    if isinstance(sb, list):
        if len(sb) > 0: scale = extract_number(sb[0])
        if len(sb) > 1: bias = extract_number(sb[1])
    elif isinstance(sb, dict):
        scale = extract_number(sb.get('scale', 1.0))
        bias = extract_number(sb.get('bias', 0.0))
    else:
        scale = extract_number(sb)
    return scale, bias


def gen_tree(splits, leaf_values, idx, indent=1):
    depth = len(splits)
    n_leaves = 1 << depth
    ind = '    ' * indent
    lines = []
    leaf_arr = ', '.join(f'{v:.8f}f' for v in leaf_values[:n_leaves])
    lines.append(f'{ind}{{  // tree {idx}')   # [1] 块作用域
    lines.append(f'{ind}    static const float leaf_vals_{idx}[{n_leaves}] = {{{leaf_arr}}};')
    lines.append(f'{ind}    int bits[{depth}];')
    for i, sp in enumerate(splits):
        lines.append(f'{ind}    bits[{i}] = (features[{sp["float_feature_index"]}] >= {sp["border"]:.8f}f) ? 1 : 0;')
    lines.append(f'{ind}    int leaf_idx = 0;')
    lines.append(f'{ind}    for (int i = {depth-1}; i >= 0; i--) leaf_idx = (leaf_idx << 1) | bits[i];')
    lines.append(f'{ind}    result += leaf_vals_{idx}[leaf_idx];')
    lines.append(f'{ind}}}')
    return lines


def export(model_path, scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    n = len(scaler.mean_)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        model.save_model(tmp.name, format='json')
        tmp_path = tmp.name
    with open(tmp_path) as f:
        mj = json.load(f)
    os.unlink(tmp_path)
    trees = mj.get('oblivious_trees')
    if not trees:
        raise ValueError("缺少 oblivious_trees")
    scale, bias = get_scale_and_bias(mj)
    print(f'树数: {len(trees)} | scale={scale} bias={bias} | 特征数: {n}')

    # ===== [2] 自检 =====
    def c_walk(feat):
        result = 0.0
        for tree in trees:
            splits = tree.get('splits')
            leaf_vals = tree.get('leaf_values')
            if not splits or not leaf_vals:
                continue
            depth = len(splits)
            bits = [1 if feat[sp['float_feature_index']] >= sp['border'] else 0 for sp in splits]
            leaf_idx = 0
            for i in range(depth - 1, -1, -1):
                leaf_idx = (leaf_idx << 1) | bits[i]
            result += leaf_vals[leaf_idx]
        return result * scale + bias

    rng = np.random.RandomState(0)
    max_diff = 0.0
    for _ in range(50):
        x = rng.randn(n).astype(np.float64)
        if rng.rand() < 0.5:
            x[5] = -1.0          # 模拟 PWPR 缺失哨兵（索引 5）
        pc = float(model.predict(x.reshape(1, -1))[0])
        diff = abs(c_walk(x) - pc)
        max_diff = max(max_diff, diff)
    print(f'自检: 50 组随机输入 vs model.predict，最大偏差 = {max_diff:.6f}')
    if max_diff > 1e-3:
        raise RuntimeError('自检失败：叶索引/scale/bias 与 CatBoost 不一致，请把本输出发回排查')

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'cb_model_before.h')
    with open(out, 'w') as f:
        f.write('// CB Before（7 特征）· oblivious 树 JSON 解析 + 内部标准化 + -1 哨兵\n')
        f.write(f'// 树数: {len(trees)}\n')
        f.write('#ifndef CB_MODEL_BEFORE_H\n#define CB_MODEL_BEFORE_H\n\n')
        f.write('#include <math.h>\n\n')
        f.write(f'#define CB_N_RAW_FEATURES {n}\n\n')
        f.write(f'static const float CB_MEAN[{n}] = {{{", ".join(f"{v:.8f}f" for v in scaler.mean_)}}};\n')
        f.write(f'static const float CB_STD[{n}] = {{{", ".join(f"{v:.8f}f" for v in scaler.scale_)}}};\n\n')
        f.write(f'static void cb_prepare(const float raw[{n}], float out[{n}]) {{\n')
        f.write(f'    for (int i = 0; i < {n}; i++) {{\n')
        f.write( '        out[i] = (raw[i] == -1.0f) ? -1.0f : (raw[i] - CB_MEAN[i]) / CB_STD[i];\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write(f'static float cb_predict_raw(const float* features) {{\n')
        f.write( '    float result = 0.0f;\n')
        for idx, tree in enumerate(trees):
            splits = tree.get('splits')
            leaf_vals = tree.get('leaf_values')
            if not splits or not leaf_vals:
                continue
            f.write('\n'.join(gen_tree(splits, leaf_vals, idx, 1)))
            f.write('\n')
        f.write(f'    return result * {scale:.8f}f + {bias:.8f}f;\n')
        f.write( '}\n\n')
        f.write(f'static float opt_predict(const float raw[{n}]) {{\n')
        f.write(f'    float std[{n}];\n')
        f.write( '    cb_prepare(raw, std);\n    return cb_predict_raw(std);\n}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('用法: python 4_cb_7.py <model.joblib> <scaler.joblib>')
        sys.exit(1)
    export(sys.argv[1], sys.argv[2])