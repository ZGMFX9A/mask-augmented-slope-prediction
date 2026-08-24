import joblib, m2cgen as m2c, numpy as np, sys, os, re

OUT_DIR = 'esp32_deploy_7feat'


def fix_m2cgen(raw, base=0.0):
    c = re.sub(r'\breturn\s+nan\s*\+', 'return', raw)
    c = re.sub(r'\breturn\s+', f'return {base:.10f} + ', c)
    c = re.sub(r'\bnan\b', '0.0', c)
    return c


def export(model_path, scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    n = len(scaler.mean_)
    raw = fix_m2cgen(m2c.export_to_c(model), 0.0).replace('double score(', 'static double model_score(')
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'lgb_model_before.h')
    with open(out, 'w') as f:
        f.write('// LGB Before（7 特征）· m2cgen + 内部标准化 + -1 哨兵\n')
        f.write('#ifndef LGB_MODEL_BEFORE_H\n#define LGB_MODEL_BEFORE_H\n\n')
        f.write('#include <math.h>\n\n')
        f.write(f'#define LGB_N_RAW_FEATURES {n}\n\n')
        f.write(f'static const double LGB_MEAN[{n}] = {{{", ".join(f"{v:.12f}" for v in scaler.mean_)}}};\n')
        f.write(f'static const double LGB_STD[{n}] = {{{", ".join(f"{v:.12f}" for v in scaler.scale_)}}};\n\n')
        f.write(f'static void lgb_prepare(const double raw[{n}], double out[{n}]) {{\n')
        f.write(f'    for (int i = 0; i < {n}; i++) {{\n')
        f.write( '        out[i] = (raw[i] == -1.0) ? -1.0 : (raw[i] - LGB_MEAN[i]) / LGB_STD[i];\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write(raw)
        f.write('\n')
        f.write(f'static double opt_predict(const double raw[{n}]) {{\n')
        f.write(f'    double std[{n}];\n')
        f.write( '    lgb_prepare(raw, std);\n    return model_score(std);\n}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('用法: python lgb_before_convert.py <model.joblib> <scaler.joblib>')
        sys.exit(1)
    export(sys.argv[1], sys.argv[2])