# ---- Task1_Server shared paths and corrected split loader ----
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = next(
    _path
    for _path in _Path(__file__).resolve().parents
    if (_path / "PROJECT_ROOT").exists()
)
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from shared.project_paths import (
    CCLE_DATA_DIR,
    GDSC_DATA_DIR,
    MAIN_BASELINE_RESULTS_DIR,
    MAIN_GCMG_RESULTS_DIR,
    PRETRAIN_PATH,
    experiment_results_dir,
    resolve_latest_run,
)
from shared.splits import load_fold_dataframes
# ----------------------------------------------------------------

import os
import datetime
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr
import time

# ==========================================
# 1. 配置参数
# ==========================================
# 随机森林参数
N_ESTIMATORS = 100  # 树的数量
N_JOBS = -1  # 使用所有CPU核心并行加速
SEED = 42

# [关键修改] 开启详细日志，让你看到每一棵树的进度
# verbose=2 会打印类似 "Building estimator 1 of 100" 的信息
VERBOSE_LEVEL = 2

# 路径管理
TIMESTAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = str(experiment_results_dir(__file__) / f'Run_RF_{TIMESTAMP}')
DATASET_DIR = str(GDSC_DATA_DIR)

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

# ==========================================
# 2. 数据加载
# ==========================================
print(f"[*] Loading Data Dictionaries...")
try:
    GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'))
    RMA_dict = joblib.load(os.path.join(DATASET_DIR, 'RMA_dict.pkl'))
    MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'))
except FileNotFoundError:
    print("Error: 数据字典文件未找到，请检查路径！")
    exit()


def get_data_for_fold(fold_num):
    print(f"    -> Constructing Data for Fold {fold_num}...")

    df_train_current, df_val_current, df_test = load_fold_dataframes(DATASET_DIR, fold_num)
    def extract_features(df, desc):
        print(f"       Extracting {desc} features ({len(df)} samples)...")
        Cell_IDs = list(df.iloc[:, 0])
        Drug_IDs = list(df.iloc[:, 1])
        IC50s = list(df.iloc[:, -1])

        X_list = []
        y_list = []

        for i in range(len(Cell_IDs)):
            c, d = str(Cell_IDs[i]), str(Drug_IDs[i])

            if d in GRAPH_dict and c in RMA_dict:
                # 1. 药物特征 (Mean Pooling)
                g_data = GRAPH_dict[d]
                if d in MolGNet_dict:
                    node_feats = MolGNet_dict[d]
                else:
                    node_feats = g_data.x

                if hasattr(node_feats, 'numpy'):
                    node_feats = node_feats.numpy()
                elif hasattr(node_feats, 'cpu'):
                    node_feats = node_feats.cpu().numpy()

                drug_vec = np.mean(node_feats, axis=0)

                # 2. 细胞特征
                cell_vec = np.array(RMA_dict[c], dtype=np.float32)

                # 3. 拼接
                feature_vec = np.concatenate([drug_vec, cell_vec])

                X_list.append(feature_vec)
                y_list.append(float(IC50s[i]))

        return np.array(X_list), np.array(y_list)

    X_train, y_train = extract_features(df_train_current, "Train")
    # RF 验证集不参与训练，只提取测试集即可节省时间，但为了完整性这里还是提取了
    X_val, y_val = extract_features(df_val_current, "Val")
    X_test, y_test = extract_features(df_test, "Test")

    return X_train, y_train, X_val, y_val, X_test, y_test


def compute_metrics(real, pred):
    return mean_squared_error(real, pred), pearsonr(real, pred)[0], r2_score(real, pred)


# ==========================================
# 3. 训练主程序
# ==========================================
final_results = []

print("\n" + "=" * 80)
print(f"|  STARTING Random Forest (RF) 5-FOLD BENCHMARK")
print(f"|  Samples: ~114k | Features: ~6500 | Trees: {N_ESTIMATORS}")
print("=" * 80)

for fold in range(5):
    print(f"\n>>> [Fold {fold}/4] Preparing Data...")
    start_time = time.time()
    X_train, y_train, X_val, y_val, X_test, y_test = get_data_for_fold(fold)

    print(f"    Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")
    print(f"    [Fold {fold}] Training RF Model (This may take 5-10 mins)...")

    # [关键修改] verbose=2 开启刷屏模式
    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        n_jobs=N_JOBS,
        random_state=SEED,
        verbose=VERBOSE_LEVEL  # 这里控制控制台输出
    )

    # 训练
    model.fit(X_train, y_train)

    print(f"    [Fold {fold}] Predicting...")
    test_pred = model.predict(X_test)

    t_mse, t_pcc, t_r2 = compute_metrics(y_test, test_pred)
    elapsed = (time.time() - start_time) / 60

    print(f"--- Fold {fold} Finished in {elapsed:.1f} min. Test PCC: {t_pcc:.4f} | R2: {t_r2:.4f}")

    final_results.append({
        'Fold': f'Fold {fold}',
        'PCC': t_pcc,
        'R2': t_r2,
        'MSE': t_mse
    })

# ==========================================
# 4. 汇总与保存
# ==========================================
df_res = pd.DataFrame(final_results)

avg_pcc = df_res['PCC'].mean()
avg_r2 = df_res['R2'].mean()
avg_mse = df_res['MSE'].mean()

avg_row = pd.DataFrame([{
    'Fold': 'Average',
    'PCC': avg_pcc,
    'R2': avg_r2,
    'MSE': avg_mse
}])

df_final = pd.concat([df_res, avg_row], ignore_index=True)

print("\n" + "=" * 80)
print("FINAL Random Forest 5-FOLD SUMMARY")
print(df_final)
print("=" * 80)

save_path = os.path.join(RESULT_DIR, 'RF_Summary.csv')
df_final.to_csv(save_path, index=False)
print(f"✅ 结果已保存至: {save_path}")