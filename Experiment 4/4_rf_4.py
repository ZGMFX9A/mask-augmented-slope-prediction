import joblib
import numpy as np
import emlearn
import sys
import os
import re
import warnings
from sklearn.exceptions import InconsistentVersionWarning

OUT_DIR = 'esp32_deploy_7feat'


def export_rf_after_to_c(model_path, scaler_path, indices_path,
                         output=os.path.join(OUT_DIR, 'rf_model_after.h')):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    selected_indices = np.load(indices_path).tolist()

    n_total = len(scaler.mean_)         # 7
    n_selected = len(selected_indices)  # 4

    sel_mean = scaler.mean_[selected_indices]
    sel_scale = scaler.scale_[selected_indices]

    print(f"总原始特征: {n_total}, 选中特征数: {n_selected}")
    print(f"选中特征索引: {selected_indices}")
    print(f"树的数量: {len(model.estimators_)}")

    print("⚙️ emlearn 正在生成 C 代码...")
    with warnings.catch_warnings(record=True) as w:
        cmodel = emlearn.convert(model, method='inline', return_type='regressor', dtype='float')
        if any(issubclass(warning.category, InconsistentVersionWarning) for warning in w):
            print("⚠️ 注意：scikit-learn 版本不一致警告")

    tmp_file = '_emlearn_tmp.h'
    cmodel.save(file=tmp_file)
    with open(tmp_file, 'r') as f:
        emlearn_code = f.read()
    os.remove(tmp_file)

    match = re.search(r'(\w+)\s+(\w+_predict)\s*\(', emlearn_code)
    if not match:
        match = re.search(r'(\w+_predict)\s*\(', emlearn_code)
    if match:
        func_name = match.group(2) if match.lastindex and match.lastindex >= 2 else match.group(1)
    else:
        print("⚠️ 无法自动识别函数名，打印 emlearn 代码前 500 字符:")
        print(emlearn_code[:500])
        raise RuntimeError("请手动检查 emlearn 生成的函数名并修改脚本")
    print(f"检测到 emlearn 预测函数名: {func_name}")

    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    with open(output, 'w') as f:
        f.write('// ============================================================\n')
        f.write('// RF 优化后（After）模型 – 自动生成的 C 推理代码（7 特征版）\n')
        f.write(f'// 树的数量: {len(model.estimators_)}   (UTSO 优化后: 10 棵)\n')
        f.write(f'// 原始特征数: {n_total} → 选中特征数: {n_selected}\n')
        f.write('// 选中索引 [1,2,3,5] = Cohesion, IFA, Slope Angle, PWPR\n')
        f.write('// 缺失 PWPR：CSV 原始列写 -1，rf_prepare 哨兵原样传入 -1（不缩放）。\n')
        f.write('// ============================================================\n\n')
        f.write('#ifndef RF_MODEL_AFTER_H\n#define RF_MODEL_AFTER_H\n\n')
        f.write('#ifdef __cplusplus\nextern "C" {\n#endif\n\n')
        f.write('#include <math.h>\n\n')
        f.write(f'#define RF_N_RAW_FEATURES {n_total}\n')
        f.write(f'#define RF_N_SELECTED {n_selected}\n\n')
        f.write(f'static const int RF_SEL_IDX[{n_selected}] = {{')
        f.write(', '.join(str(i) for i in selected_indices))
        f.write('};\n\n')
        f.write(f'static const float RF_MEAN[{n_selected}] = {{')
        f.write(', '.join(f'{v:.8f}f' for v in sel_mean))
        f.write('};\n')
        f.write(f'static const float RF_STD[{n_selected}] = {{')
        f.write(', '.join(f'{v:.8f}f' for v in sel_scale))
        f.write('};\n\n')
        f.write(f'static void rf_prepare(const float raw[{n_total}],\n')
        f.write(f'                       float out[{n_selected}]) {{\n')
        f.write(f'    for (int i = 0; i < {n_selected}; i++) {{\n')
        f.write( '        int idx = RF_SEL_IDX[i];\n')
        f.write( '        out[i] = (raw[idx] == -1.0f) ? -1.0f\n')
        f.write( '                 : (raw[idx] - RF_MEAN[i]) / RF_STD[i];\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write('// ===== emlearn 生成的模型推理代码（模型数组驻留 Flash XIP） =====\n')
        f.write(emlearn_code)
        f.write('\n')
        f.write(f'static float opt_predict(const float raw[{n_total}]) {{\n')
        f.write(f'    float selected[{n_selected}];\n')
        f.write( '    rf_prepare(raw, selected);\n')
        f.write(f'    return {func_name}(selected, {n_selected});\n')
        f.write( '}\n\n')
        f.write('#ifdef __cplusplus\n}\n#endif\n\n')
        f.write('#endif\n')

    print(f'✅ 已导出至: {output}')


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print('用法: python 4_rf_4.py <model.joblib> <scaler.joblib> <selected_indices.npy>')
        sys.exit(1)
    model_path = sys.argv[1]
    scaler_path = sys.argv[2]
    indices_path = sys.argv[3]
    out = sys.argv[4] if len(sys.argv) > 4 else os.path.join(OUT_DIR, 'rf_model_after.h')
    export_rf_after_to_c(model_path, scaler_path, indices_path, out)