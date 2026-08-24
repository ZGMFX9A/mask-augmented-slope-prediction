import joblib, m2cgen as m2c, numpy as np, sys, os, re

OUT_DIR = 'esp32_deploy_7feat'


def fix_m2cgen(raw, base=0.0):
    c = re.sub(r'\breturn\s+nan\s*\+', 'return', raw)
    c = re.sub(r'\breturn\s+', f'return {base:.10f} + ', c)
    c = re.sub(r'\bnan\b', '0.0', c)
    return c


def export(model_path, scaler_path, indices_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    sel = np.load(indices_path).tolist()
    n_total = len(scaler.mean_)
    n_sel = len(sel)
    sel_mean = scaler.mean_[sel]
    sel_scale = scaler.scale_[sel]
    raw = fix_m2cgen(m2c.export_to_c(model), 0.0).replace('double score(', 'static double model_score(')
    print(f'总特征: {n_total} | 选中: {sel}')
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'lgb_model_after.h')
    with open(out, 'w') as f:
        f.write('// LGB After（7 特征）· 特征选择 + 内部标准化 + -1 哨兵\n')
        f.write(f'// 选中索引: {sel}\n')
        f.write('#ifndef LGB_MODEL_AFTER_H\n#define LGB_MODEL_AFTER_H\n\n')
        f.write('#include <math.h>\n\n')
        f.write(f'#define LGB_N_RAW_FEATURES {n_total}\n')
        f.write(f'#define LGB_N_SELECTED {n_sel}\n')
        f.write(f'static const int LGB_SEL_IDX[{n_sel}] = {{{", ".join(str(i) for i in sel)}}};\n')
        f.write(f'static const double LGB_MEAN[{n_sel}] = {{{", ".join(f"{v:.12f}" for v in sel_mean)}}};\n')
        f.write(f'static const double LGB_STD[{n_sel}] = {{{", ".join(f"{v:.12f}" for v in sel_scale)}}};\n\n')
        f.write(f'static void lgb_prepare(const double raw[{n_total}], double out[{n_sel}]) {{\n')
        f.write(f'    for (int i = 0; i < {n_sel}; i++) {{\n')
        f.write( '        int idx = LGB_SEL_IDX[i];\n')
        f.write( '        out[i] = (raw[idx] == -1.0) ? -1.0 : (raw[idx] - LGB_MEAN[i]) / LGB_STD[i];\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write(raw)
        f.write('\n')
        f.write(f'static double opt_predict(const double raw[{n_total}]) {{\n')
        f.write(f'    double sel_f[{n_sel}];\n')
        f.write( '    lgb_prepare(raw, sel_f);\n    return model_score(sel_f);\n}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print('用法: python lgb_after_convert.py <model.joblib> <scaler.joblib> <selected_indices.npy>')
        sys.exit(1)
    export(sys.argv[1], sys.argv[2], sys.argv[3])