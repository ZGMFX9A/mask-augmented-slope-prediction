import joblib, numpy as np, sys, os

OUT_DIR = 'esp32_deploy_7feat'


def gen_tree(tree, node_id, depth=1):
    indent = '    ' * depth
    if tree.children_left[node_id] == tree.children_right[node_id]:
        return f'{indent}tree_pred = {tree.value[node_id][0][0]:.8f}f;\n'
    code = f'{indent}if (features[{tree.feature[node_id]}] < {tree.threshold[node_id]:.8f}f) {{\n'
    code += gen_tree(tree, tree.children_left[node_id], depth + 1)
    code += f'{indent}}} else {{\n'
    code += gen_tree(tree, tree.children_right[node_id], depth + 1)
    code += f'{indent}}}\n'
    return code


def export(model_path, scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    n = len(scaler.mean_)            # 7
    init_val = model.init_.predict(np.zeros((1, n)))[0]
    lr = model.learning_rate
    trees = model.estimators_.reshape(-1)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'gb_model_before.h')
    with open(out, 'w') as f:
        f.write('// GB Before（7 特征）· 内部标准化 + -1 哨兵\n')
        f.write(f'// 树数: {len(trees)} | 学习率: {lr}\n')
        f.write('#ifndef GB_MODEL_BEFORE_H\n#define GB_MODEL_BEFORE_H\n\n')
        f.write('#include <math.h>\n#include <stdint.h>\n\n')
        f.write(f'#define GB_N_RAW_FEATURES {n}\n\n')
        f.write(f'static const float GB_INIT_PRED = {init_val:.8f}f;\n')
        f.write(f'static const float GB_LR = {lr:.8f}f;\n')
        f.write(f'static const float GB_MEAN[{n}] = {{{", ".join(f"{v:.8f}f" for v in scaler.mean_)}}};\n')
        f.write(f'static const float GB_STD[{n}] = {{{", ".join(f"{v:.8f}f" for v in scaler.scale_)}}};\n\n')
        f.write(f'static void gb_prepare(const float raw[{n}], float out[{n}]) {{\n')
        f.write(f'    for (int i = 0; i < {n}; i++) {{\n')
        f.write( '        out[i] = (raw[i] == -1.0f) ? -1.0f : (raw[i] - GB_MEAN[i]) / GB_STD[i];\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write(f'static float gb_predict_raw(const float features[{n}]) {{\n')
        f.write( '    float result = GB_INIT_PRED;\n')
        for i, est in enumerate(trees):
            f.write(f'    // Tree {i}\n')
            f.write( '    {\n        float tree_pred;\n')
            f.write(gen_tree(est.tree_, 0, depth=2))
            f.write( '        result += GB_LR * tree_pred;\n    }\n')
        f.write( '    return result;\n}\n\n')
        f.write(f'static float opt_predict(const float raw[{n}]) {{\n')
        f.write(f'    float std[{n}];\n')
        f.write( '    gb_prepare(raw, std);\n    return gb_predict_raw(std);\n}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('用法: python gb_before_convert.py <model.joblib> <scaler.joblib>')
        sys.exit(1)
    export(sys.argv[1], sys.argv[2])