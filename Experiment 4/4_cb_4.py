import os, json, tempfile, joblib, numpy as np, sys

OUT_DIR = 'esp32_deploy_7feat'


def extract_number(v):
    while isinstance(v, list) and len(v) > 0:
        v = v[0]
    return float(v) if isinstance(v, (int, float)) else 1.0


def export(model_path, scaler_path, indices_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    selected_indices = np.load(indices_path).tolist()
    n_raw = scaler.mean_.shape[0]
    n_sel = len(selected_indices)
    print(f'选中特征原始索引: {selected_indices} | 原始特征数: {n_raw}')

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        model.save_model(tmp.name, format='json')
        tmp_path = tmp.name
    with open(tmp_path) as f:
        mj = json.load(f)
    os.unlink(tmp_path)

    trees = mj.get('oblivious_trees')
    if not trees:
        raise ValueError("缺少 oblivious_trees")

    sb = mj.get('scale_and_bias', [1.0, 0.0])
    if isinstance(sb, list):
        scale = extract_number(sb[0]) if len(sb) > 0 else 1.0
        bias = extract_number(sb[1]) if len(sb) > 1 else 0.0
    else:
        scale = float(sb) if isinstance(sb, (int, float)) else 1.0
        bias = 0.0
    print(f'scale={scale} bias={bias} | 树数: {len(trees)}')

    need_mapping = False
    test_split = trees[0].get('splits', [])[0] if trees else None
    mapping = None
    if test_split:
        orig_idx = test_split.get('float_feature_index', -1)
        if orig_idx >= n_sel:
            need_mapping = True
            mapping = {orig: local for local, orig in enumerate(selected_indices)}
            print('分裂特征为原始全局索引，已建立映射。')

    # ===== [3] 自检：按 C 语义走树，对照 model.predict =====
    def c_walk(feat):
        result = 0.0
        for tree in trees:
            splits = tree.get('splits')
            leaf_vals = tree.get('leaf_values')
            if not splits or not leaf_vals:
                continue
            depth = len(splits)
            bits = []
            for sp in splits:
                orig_idx = sp['float_feature_index']
                f_idx = mapping[orig_idx] if need_mapping else orig_idx
                bits.append(1 if feat[f_idx] >= sp['border'] else 0)
            leaf_idx = 0
            for i in range(depth - 1, -1, -1):
                leaf_idx = (leaf_idx << 1) | bits[i]
            result += leaf_vals[leaf_idx]
        return result * scale + bias

    rng = np.random.RandomState(0)
    max_diff = 0.0
    for _ in range(50):
        x = rng.randn(n_sel).astype(np.float64)
        if rng.rand() < 0.5:
            x[3] = -1.0          # 选中特征里 PWPR 是局部索引 3
        pc = float(model.predict(x.reshape(1, -1))[0])
        diff = abs(c_walk(x) - pc)
        max_diff = max(max_diff, diff)
    print(f'自检: 50 组随机输入 vs model.predict，最大偏差 = {max_diff:.6f}')
    if max_diff > 1e-3:
        raise RuntimeError('自检失败：映射/叶索引/scale-bias 不一致，请把本输出发回排查')

    code_lines = []
    code_lines.append('static double model_predict(const double* features) {')
    code_lines.append('    double result = 0.0;')
    for t_idx, tree in enumerate(trees):
        splits = tree.get('splits')
        leaf_vals = tree.get('leaf_values')
        if not splits or not leaf_vals:
            continue
        depth = len(splits)
        n_leaves = 1 << depth
        leaf_arr = ', '.join(f'{v:.8f}' for v in leaf_vals[:n_leaves])
        code_lines.append(f'    {{  // tree {t_idx}')
        code_lines.append(f'        static const double leaf_vals_{t_idx}[{n_leaves}] = {{{leaf_arr}}};')
        code_lines.append(f'        int bits[{depth}];')
        for i, sp in enumerate(splits):
            orig_idx = sp['float_feature_index']
            feat_idx = mapping[orig_idx] if need_mapping else orig_idx
            code_lines.append(f'        bits[{i}] = (features[{feat_idx}] >= {sp["border"]:.8f}) ? 1 : 0;')
        code_lines.append('        int leaf_idx = 0;')
        code_lines.append(f'        for (int i = {depth-1}; i >= 0; i--) leaf_idx = (leaf_idx << 1) | bits[i];')
        code_lines.append(f'        result += leaf_vals_{t_idx}[leaf_idx];')
        code_lines.append('    }')
    code_lines.append(f'    return result * {scale:.8f} + {bias:.8f};')
    code_lines.append('}')
    tree_code = '\n'.join(code_lines)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'cb_model_after.h')
    with open(out, 'w') as f:
        f.write('// CB After（7 特征）· oblivious 树 JSON 解析 + 特征选择 + -1 哨兵（已自检）\n')
        f.write(f'// 选中索引: {selected_indices}\n')
        f.write('#ifndef CB_MODEL_AFTER_H\n#define CB_MODEL_AFTER_H\n\n')
        f.write('#include <math.h>\n\n')
        f.write(f'#define CB_N_RAW_FEATURES {n_raw}\n')
        f.write(f'#define CB_N_SELECTED_FEATURES {n_sel}\n\n')
        f.write(f'static const double CB_MEANS[] = {{ {", ".join(f"{x:.12f}" for x in scaler.mean_)} }};\n')
        f.write(f'static const double CB_STDS[] = {{ {", ".join(f"{x:.12f}" for x in scaler.scale_)} }};\n\n')
        f.write(f'static const int CB_SELECTED_IDX[] = {{ {", ".join(str(i) for i in selected_indices)} }};\n\n')
        f.write('static inline void cb_standardize(const double raw[], double out[]) {\n')
        f.write('    for (int i = 0; i < CB_N_RAW_FEATURES; i++) {\n')
        f.write('        out[i] = (raw[i] == -1.0) ? -1.0 : (raw[i] - CB_MEANS[i]) / CB_STDS[i];\n')
        f.write('    }\n')
        f.write('}\n\n')
        f.write(tree_code)
        f.write('\n')
        f.write('static double opt_predict(const double raw[CB_N_RAW_FEATURES]) {\n')
        f.write('    double std[CB_N_RAW_FEATURES];\n')
        f.write('    double sel[CB_N_SELECTED_FEATURES];\n')
        f.write('    cb_standardize(raw, std);\n')
        f.write('    for (int i = 0; i < CB_N_SELECTED_FEATURES; i++) sel[i] = std[CB_SELECTED_IDX[i]];\n')
        f.write('    return model_predict(sel);\n')
        f.write('}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print('用法: python 4_cb_4.py <model.joblib> <scaler.joblib> <selected_indices.npy>')
        sys.exit(1)
    export(sys.argv[1], sys.argv[2], sys.argv[3])