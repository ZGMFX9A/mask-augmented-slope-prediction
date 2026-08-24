import joblib, numpy as np, re, json, sys, os

OUT_DIR = 'esp32_deploy_7feat'


def export(model_path, scaler_path, indices_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    sel = np.load(indices_path).tolist()
    n_total = len(scaler.mean_)
    n_sel = len(sel)
    means = scaler.mean_[sel]
    scales = scaler.scale_[sel]

    booster = model.get_booster()
    config = json.loads(booster.save_config())
    raw_bs = config['learner']['learner_model_param']['base_score']
    m = re.search(r'[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?', raw_bs)
    base_score = float(m.group()) if m else 0.5
    print(f'base_score = {base_score}')

    dump = booster.get_dump(with_stats=True)
    trees = []
    for ts in dump:
        nodes = []
        for line in ts.split('\n'):
            line = line.strip()
            if not line or line.startswith('booster'):
                continue
            lf = re.match(r'(\d+):leaf=(-?[\d.eE+-]+)', line)
            if lf:
                nodes.append({'id': int(lf.group(1)), 'leaf': float(lf.group(2))})
                continue
            nd = re.match(r'(\d+):\[f(\d+)<([-\d.eE+]+)\]\s*yes=(\d+),no=(\d+)', line)
            if nd:
                nodes.append({'id': int(nd.group(1)), 'feature': int(nd.group(2)),
                              'threshold': float(nd.group(3)), 'yes': int(nd.group(4)),
                              'no': int(nd.group(5))})
        trees.append(nodes)
    print(f'树数: {len(trees)} | 选中: {sel}')

    all_left, all_right, all_feat, all_thr, all_val, all_leaf, roots = [], [], [], [], [], [], []
    off = 0
    for tree in trees:
        roots.append(off)
        id2idx = {n['id']: i for i, n in enumerate(tree)}
        for nd in tree:
            if 'leaf' in nd:
                all_left.append(-1); all_right.append(-1); all_feat.append(-1)
                all_thr.append(0.0); all_val.append(nd['leaf']); all_leaf.append(1)
            else:
                all_left.append(off + id2idx[nd['yes']])
                all_right.append(off + id2idx[nd['no']])
                all_feat.append(nd['feature']); all_thr.append(nd['threshold'])
                all_val.append(0.0); all_leaf.append(0)
        off += len(tree)
    total = len(all_val)
    print(f'总节点: {total}')

    # ===== [2] 自检：按 C 语义走树，对照 model.predict =====
    def c_walk(feat):
        score = base_score
        for t in range(len(trees)):
            n = roots[t]
            while not all_leaf[n]:
                n = all_left[n] if feat[all_feat[n]] < all_thr[n] else all_right[n]
            score += all_val[n]
        return score

    rng = np.random.RandomState(0)
    max_diff = 0.0
    for _ in range(50):
        x = rng.randn(n_sel).astype(np.float64)
        if rng.rand() < 0.5:
            x[3] = -1.0          # 模拟 PWPR 缺失哨兵
        pc = float(model.predict(x.reshape(1, -1))[0])
        diff = abs(c_walk(x) - pc)
        max_diff = max(max_diff, diff)
    print(f'自检: 50 组随机输入 vs model.predict，最大偏差 = {max_diff:.6f}')
    if max_diff > 1e-3:
        raise RuntimeError('自检失败：导出结构与 model.predict 不一致，请把以上输出发回排查')

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'xgb_model_after.h')

    def wf(name, vals, per=8):
        lines = [f'static const float {name}[{len(vals)}] = {{']
        for i in range(0, len(vals), per):
            c = vals[i:i+per]
            lines.append('    ' + ', '.join(f'{v:.8f}f' for v in c) + (',' if i+per < len(vals) else ''))
        lines.append('};')
        return '\n'.join(lines)

    def wi(name, vals, dtype):
        return f'static const {dtype} {name}[{len(vals)}] = {{{", ".join(str(int(v)) for v in vals)}}};'

    with open(out, 'w') as f:
        f.write('// XGB After（7 特征）· 紧凑数组推理 + -1 哨兵（子节点为全局索引，已自检）\n')
        f.write('#ifndef XGB_MODEL_AFTER_H\n#define XGB_MODEL_AFTER_H\n\n')
        f.write('#include <math.h>\n#include <stdint.h>\n\n')
        f.write(f'#define XGB_N_RAW_FEATURES {n_total}\n')
        f.write(f'#define XGB_N_SELECTED {n_sel}\n')
        f.write(f'#define XGB_N_TREES {len(trees)}\n')
        f.write(f'#define XGB_TOTAL_NODES {total}\n')
        f.write(f'#define XGB_BASE {base_score:.8f}f\n\n')
        f.write(f'static const int XGB_SEL[{n_sel}] = {{{", ".join(str(i) for i in sel)}}};\n')
        f.write(f'static const float XGB_MEAN[{n_sel}] = {{{", ".join(f"{v:.8f}f" for v in means)}}};\n')
        f.write(f'static const float XGB_SCALE[{n_sel}] = {{{", ".join(f"{v:.8f}f" for v in scales)}}};\n\n')
        f.write(f'static void xgb_standardize(const float raw[{n_total}], float out[{n_sel}]) {{\n')
        f.write(f'    for (int i = 0; i < {n_sel}; i++) {{\n')
        f.write( '        int idx = XGB_SEL[i];\n')
        f.write( '        if (raw[idx] == -1.0f) { out[i] = -1.0f; }\n')
        f.write( '        else { out[i] = (fabsf(XGB_SCALE[i]) < 1e-12f) ? 0.0f : (raw[idx] - XGB_MEAN[i]) / XGB_SCALE[i]; }\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write(wf('xgb_leaves', all_val) + '\n')
        f.write(wf('xgb_thresholds', all_thr) + '\n')
        f.write(wi('xgb_left', all_left, 'int16_t') + '\n')
        f.write(wi('xgb_right', all_right, 'int16_t') + '\n')
        f.write(wi('xgb_feat', all_feat, 'int16_t') + '\n')
        f.write(wi('xgb_isleaf', all_leaf, 'int16_t') + '\n')
        f.write(wi('xgb_roots', roots, 'int32_t') + '\n')
        f.write(f'static float xgb_predict_raw(const float feat[{n_sel}]) {{\n')
        f.write( '    float score = XGB_BASE;\n')
        f.write( '    for (int t = 0; t < XGB_N_TREES; t++) {\n')
        f.write( '        int n = xgb_roots[t];\n')
        f.write( '        while (!xgb_isleaf[n]) {\n')
        f.write( '            n = (feat[xgb_feat[n]] < xgb_thresholds[n]) ? xgb_left[n] : xgb_right[n];\n')
        f.write( '        }\n')
        f.write( '        score += xgb_leaves[n];\n')
        f.write( '    }\n')
        f.write( '    return score;\n')
        f.write( '}\n\n')
        f.write(f'static float opt_predict(const float raw[{n_total}]) {{\n')
        f.write(f'    float std[{n_sel}];\n')
        f.write( '    xgb_standardize(raw, std);\n    return xgb_predict_raw(std);\n}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print('用法: python 4_xgb_4.py <model.joblib> <scaler.joblib> <selected_indices.npy>')
        sys.exit(1)
    export(sys.argv[1], sys.argv[2], sys.argv[3])