import joblib, numpy as np, sys, os

OUT_DIR = 'esp32_deploy_7feat'
MAX_DEPTH_DEFAULT = 6


def collect_tree(model, max_depth):
    all_left, all_right, all_feat, all_thr, all_val = [], [], [], [], []
    roots = []
    for est in model.estimators_:
        t = est.tree_
        n = t.node_count
        left, right = t.children_left, t.children_right
        feat, thr, val = t.feature, t.threshold, t.value
        depth = np.full(n, -1, dtype=np.int32)
        depth[0] = 0
        q = [0]; h = 0
        while h < len(q):
            u = q[h]; h += 1
            if left[u] != right[u] and depth[u] < max_depth:
                for c in (left[u], right[u]):
                    if depth[c] == -1:
                        depth[c] = depth[u] + 1
                        q.append(c)
        local = {}
        for u in range(n):
            if depth[u] >= 0:
                local[u] = len(local)
        roots.append(len(all_left))
        for u in range(n):
            if depth[u] < 0:
                continue
            if left[u] == right[u] or depth[u] >= max_depth:
                all_left.append(-1); all_right.append(-1)
                all_feat.append(-1); all_thr.append(0.0)
                all_val.append(float(val[u][0][0]))
            else:
                all_left.append(local[left[u]])
                all_right.append(local[right[u]])
                all_feat.append(int(feat[u]))
                all_thr.append(float(thr[u]))
                all_val.append(0.0)
    return all_left, all_right, all_feat, all_thr, all_val, roots


def export(model_path, scaler_path, max_depth=MAX_DEPTH_DEFAULT):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    n_total = len(scaler.mean_)
    sel = list(range(n_total))
    n_sel = len(sel)
    sel_mean = scaler.mean_[sel]
    sel_scale = scaler.scale_[sel]
    orig = sum(e.tree_.node_count for e in model.estimators_)
    L, R, F, T, V, roots = collect_tree(model, max_depth)
    total = len(L)
    print(f'原始节点: {orig:,} | 截断后: {total:,} | 编译体积约 {total*13/1e6:.1f} MB '
          f'| SRAM 约 {total*13/1024:.0f} KB')

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'rf_model_before.h')

    def wf_float(name, values, per=8):
        lines = [f'static float {name}[{len(values)}] = {{']
        for i in range(0, len(values), per):
            c = values[i:i+per]
            lines.append('    ' + ', '.join(f'{v:.6f}f' for v in c) + (',' if i+per < len(values) else ''))
        lines.append('};')
        return '\n'.join(lines)

    def wf_int(name, values, dtype, per=16):
        lines = [f'static {dtype} {name}[{len(values)}] = {{']
        for i in range(0, len(values), per):
            c = values[i:i+per]
            lines.append('    ' + ', '.join(str(int(v)) for v in c) + (',' if i+per < len(values) else ''))
        lines.append('};')
        return '\n'.join(lines)

    with open(out, 'w') as f:
        f.write(f'// RF Before（7 特征）· 深度截断 <{max_depth} · 数组在 .data(片上SRAM)\n')
        f.write(f'// 树数: {len(model.estimators_)} | 节点: {total}（原始 {orig}）| 模型约 {total*13/1024:.0f} KB\n')
        f.write('// -1 哨兵：raw==-1 原样传入（与 utso.py 一致）\n')
        f.write('#ifndef RF_MODEL_BEFORE_H\n#define RF_MODEL_BEFORE_H\n\n')
        f.write('#include <math.h>\n#include <stdint.h>\n\n')
        f.write(f'#define RF_N_RAW_FEATURES {n_total}\n')
        f.write(f'#define RF_N_SELECTED {n_sel}\n')
        f.write(f'#define RF_N_TREES {len(model.estimators_)}\n')
        f.write(f'#define RF_MAX_DEPTH {max_depth}\n')
        f.write(f'#define RF_TOTAL_NODES {total}\n\n')
        f.write(f'static const int RF_SEL_IDX[{n_sel}] = {{{", ".join(str(i) for i in sel)}}};\n\n')
        f.write(f'static const float RF_MEAN[{n_sel}] = {{{", ".join(f"{v:.8f}f" for v in sel_mean)}}};\n')
        f.write(f'static const float RF_STD[{n_sel}] = {{{", ".join(f"{v:.8f}f" for v in sel_scale)}}};\n\n')
        f.write(f'static void rf_prepare(const float raw[{n_total}], float out[{n_sel}]) {{\n')
        f.write(f'    for (int i = 0; i < {n_sel}; i++) {{\n')
        f.write( '        int idx = RF_SEL_IDX[i];\n')
        f.write( '        out[i] = (raw[idx] == -1.0f) ? -1.0f : (raw[idx] - RF_MEAN[i]) / RF_STD[i];\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write('// 模型数组（无 const → .data/片上SRAM）\n')
        f.write(wf_int('rf_left', L, 'int16_t') + '\n')
        f.write(wf_int('rf_right', R, 'int16_t') + '\n')
        f.write(wf_int('rf_feat', F, 'int8_t') + '\n')
        f.write(wf_float('rf_thr', T) + '\n')
        f.write(wf_float('rf_val', V) + '\n')
        f.write(wf_int('rf_roots', roots, 'int32_t') + '\n')
        f.write(f'static float rf_predict_raw(const float feat[{n_sel}]) {{\n')
        f.write( '    float score = 0.0f;\n')
        f.write( '    for (int t = 0; t < RF_N_TREES; t++) {\n')
        f.write( '        int base = rf_roots[t];\n')
        f.write( '        int n = base;\n')
        f.write( '        while (rf_left[n] >= 0) {\n')
        f.write( '            int child = (feat[rf_feat[n]] < rf_thr[n]) ? rf_left[n] : rf_right[n];\n')
        f.write( '            n = base + child;\n')
        f.write( '        }\n')
        f.write( '        score += rf_val[n];\n')
        f.write( '    }\n')
        f.write( '    return score / (float)RF_N_TREES;\n')
        f.write( '}\n\n')
        f.write(f'static float opt_predict(const float raw[{n_total}]) {{\n')
        f.write(f'    float sel_f[{n_sel}];\n')
        f.write( '    rf_prepare(raw, sel_f);\n')
        f.write( '    return rf_predict_raw(sel_f);\n')
        f.write( '}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('用法: python 4_rf_7.py <model.joblib> <scaler.joblib> [MAX_DEPTH]')
        sys.exit(1)
    md = int(sys.argv[3]) if len(sys.argv) > 3 else MAX_DEPTH_DEFAULT
    export(sys.argv[1], sys.argv[2], md)