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


def export(model_path, scaler_path, indices_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    sel = np.load(indices_path).tolist()
    n_total = len(scaler.mean_)
    n_sel = len(sel)
    sel_mean = scaler.mean_[sel]
    sel_scale = scaler.scale_[sel]
    init_val = model.init_.predict(np.zeros((1, n_total)))[0]
    lr = model.learning_rate
    trees = model.estimators_.reshape(-1)
    print(f'总特征: {n_total} | 选中: {sel} | 树数: {len(trees)}')
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'gb_model_after.h')
    with open(out, 'w') as f:
        f.write('// GB After（7 特征）· 特征选择 + 内部标准化 + -1 哨兵\n')
        f.write(f'// 树数: {len(trees)} | 选中索引: {sel}\n')
        f.write('#ifndef GB_MODEL_AFTER_H\n#define GB_MODEL_AFTER_H\n\n')
        f.write('#include <math.h>\n#include <stdint.h>\n\n')
        f.write(f'#define GB_N_RAW_FEATURES {n_total}\n')
        f.write(f'#define GB_N_SELECTED {n_sel}\n')
        f.write(f'static const int GB_SEL_IDX[{n_sel}] = {{{", ".join(str(i) for i in sel)}}};\n')
        f.write(f'static const float GB_INIT_PRED = {init_val:.8f}f;\n')
        f.write(f'static const float GB_LR = {lr:.8f}f;\n')
        f.write(f'static const float GB_MEAN[{n_sel}] = {{{", ".join(f"{v:.8f}f" for v in sel_mean)}}};\n')
        f.write(f'static const float GB_STD[{n_sel}] = {{{", ".join(f"{v:.8f}f" for v in sel_scale)}}};\n\n')
        f.write(f'static void gb_prepare(const float raw[{n_total}], float out[{n_sel}]) {{\n')
        f.write(f'    for (int i = 0; i < {n_sel}; i++) {{\n')
        f.write( '        int idx = GB_SEL_IDX[i];\n')
        f.write( '        out[i] = (raw[idx] == -1.0f) ? -1.0f : (raw[idx] - GB_MEAN[i]) / GB_STD[i];\n')
        f.write( '    }\n')
        f.write( '}\n\n')
        f.write(f'static float gb_predict_raw(const float features[{n_sel}]) {{\n')
        f.write( '    float result = GB_INIT_PRED;\n')
        for i, est in enumerate(trees):
            f.write(f'    // Tree {i}\n')
            f.write( '    {\n        float tree_pred;\n')
            f.write(gen_tree(est.tree_, 0, depth=2))
            f.write( '        result += GB_LR * tree_pred;\n    }\n')
        f.write( '    return result;\n}\n\n')
        f.write(f'static float opt_predict(const float raw[{n_total}]) {{\n')
        f.write(f'    float sel_f[{n_sel}];\n')
        f.write( '    gb_prepare(raw, sel_f);\n    return gb_predict_raw(sel_f);\n}\n\n')
        f.write('#endif\n')
    print(f'✅ {out}')


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print('用法: python gb_after_convert.py <model.joblib> <scaler.joblib> <selected_indices.npy>')
        sys.exit(1)
    export(sys.argv[1], sys.argv[2], sys.argv[3])