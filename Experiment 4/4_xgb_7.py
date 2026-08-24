import joblib, m2cgen as m2c, numpy as np, sys, os, re, json

OUT_DIR = 'esp32_deploy_7feat'


def export(model_path, scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    n = len(scaler.mean_)

    # [2] 解析真实 base_score（m2cgen 在部分 xgboost 版本下解析成 nan）
    booster = model.get_booster()
    config = json.loads(booster.save_config())
    raw_bs = config['learner']['learner_model_param']['base_score']
    m = re.search(r'[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?', raw_bs)
    base_score = float(m.group()) if m else 0.5
    print(f'base_score = {base_score}')

    raw = m2c.export_to_c(model)
    raw = raw.replace('double score(', 'static double model_score(')
    # 修复 nan（C 中 nan 是函数名，不能参与运算）
    raw = re.sub(r'\breturn\s+nan\s*\+', f'return {base_score:.10f} + ', raw)
    raw = re.sub(r'\bnan\b', '0.0', raw)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'xgb_model_before.h')
    with open(out, 'w') as f:
        f.write('// XGB Before（7 特征）· m2cgen + 内部标准化 + -1 哨兵\n')
        f.write('#ifndef XGB_MODEL_BEFORE_H\n#define XGB_MODEL_BEFORE_H\n\n')
        f.write('#include <math.h>\n#include <stdint.h>\n\n')
        f.write(f'#define XGB_N_RAW_FEATURES {n}\n\n')
        f.write(f'static const double XGB_MEAN[{n}] = {{{", ".join(f"{v:.12f}" for v in scaler.mean_)}}};\n')
        f.write(f'static const double XGB_STD[{n}] = {{{", ".join(f"{v:.12f}" for v in scaler.scale_)}}};\n\n')
        f.write(f'static void xgb_prepare(const double raw[{n}], double out[{n}]) {{\n')
        f.write(f'    for (int i = 0; i < {n}; i++) {{\n')
        f.write( '        out[i] = (raw[i] == -1.0) ? -1.0 : (raw[i] - XGB_MEAN[i]) / XGB_STD[i];\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write(raw)
        f.write('\n')
        f.write(f'static double opt_predict(const double raw[{n}]) {{\n')
        f.write(f'    double std[{n}];\n')
        f.write( '    xgb_prepare(raw, std);\n    return model_score(std);\n}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('用法: python 4_xgb_7.py <model.joblib> <scaler.joblib>')
        sys.exit(1)
    export(sys.argv[1], sys.argv[2])