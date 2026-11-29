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

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import datetime
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr
from torch_geometric.data import Batch, Data, Dataset
from abc import ABC

# ==========================================
# [关键修改] 引入 GraphDRP 模型
# ==========================================
from Model_GraphDRP import GraphDRP

# ==========================================
# 1. 配置参数
# ==========================================
BATCH_SIZE = 128
EPOCHS = 80
LR = 0.0001
SEED = 42

# [开启 GPU]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Running on DEVICE: {DEVICE}")

# 路径管理
TIMESTAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# [修改] 结果保存文件夹改为 GraphDRP
RESULT_DIR = str(experiment_results_dir(__file__) / f'Run_GraphDRP_{TIMESTAMP}')
DATASET_DIR = str(GDSC_DATA_DIR)

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

# ==========================================
# 2. 数据加载 (和 DeepCDR/RegGAN 完全一致)
# ==========================================
print(f"[*] Loading Data Dictionaries...")
GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'))
RMA_dict = joblib.load(os.path.join(DATASET_DIR, 'RMA_dict.pkl'))
MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'))


class MyDataSet(Dataset, ABC):
    def __init__(self, graphs): self._graphs = graphs

    def __getitem__(self, idx): return self._graphs[idx]

    def __len__(self): return len(self._graphs)


class CollateFn:
    def __init__(self, follow_batch=None, exclude_keys=None):
        self.follow_batch = follow_batch;
        self.exclude_keys = exclude_keys

    def __call__(self, batch):
        pyg_list = [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr,
                         GEF=g.GEF, ic50=g.ic50) for g in batch]
        return Batch.from_data_list(pyg_list, self.follow_batch, self.exclude_keys)


def get_data_for_fold(fold_num):
    print(f"    -> Constructing Data for Fold {fold_num}...")

    df_train_current, df_val_current, df_test = load_fold_dataframes(DATASET_DIR, fold_num)
    def df_to_graphs(df):
        Cell = list(df.iloc[:, 0])
        Drug = list(df.iloc[:, 1])
        IC50 = list(df.iloc[:, -1])
        Graph = []
        for i in range(len(Cell)):
            c, d = str(Cell[i]), str(Drug[i])
            if d in GRAPH_dict and c in RMA_dict:
                g_data = GRAPH_dict[d]
                x_feat = MolGNet_dict[d] if d in MolGNet_dict else g_data.x
                new_g = Data(x=x_feat, edge_index=g_data.edge_index,
                             GEF=torch.tensor(RMA_dict[c], dtype=torch.float32).unsqueeze(0),
                             ic50=torch.tensor([float(IC50[i])], dtype=torch.float32))
                Graph.append(new_g)
        return Graph

    return df_to_graphs(df_train_current), df_to_graphs(df_val_current), df_to_graphs(df_test)


def compute_metrics(real, pred):
    return mean_squared_error(real, pred), pearsonr(real, pred)[0], r2_score(real, pred)


# ==========================================
# 3. 训练主程序
# ==========================================
final_results = []

print("\n" + "=" * 80)
print(f"|  STARTING GraphDRP 5-FOLD BENCHMARK (GPU Mode)")
print("=" * 80)

for fold in range(5):
    print(f"\n>>> [Fold {fold}/4] Training GraphDRP...")
    Gtrain, Gval, Gtest = get_data_for_fold(fold)

    drug_dim = Gtrain[0].x.shape[1]
    cell_dim = Gtrain[0].GEF.shape[1]

    train_loader = DataLoader(MyDataSet(Gtrain), batch_size=BATCH_SIZE, shuffle=True, collate_fn=CollateFn())
    val_loader = DataLoader(MyDataSet(Gval), batch_size=BATCH_SIZE, shuffle=False, collate_fn=CollateFn())
    test_loader = DataLoader(MyDataSet(Gtest), batch_size=BATCH_SIZE, shuffle=False, collate_fn=CollateFn())

    # [修改] 实例化 GraphDRP
    model = GraphDRP(drug_in_channels=drug_dim, cell_in_channels=cell_dim).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_pcc = -1.0
    best_test_res = (0, 0, 0)

    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output.view(-1), batch.ic50)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        v_real, v_pred = [], []
        t_real, t_pred = [], []

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                v_pred.extend(model(batch).view(-1).cpu().tolist())
                v_real.extend(batch.ic50.cpu().tolist())
            for batch in test_loader:
                batch = batch.to(DEVICE)
                t_pred.extend(model(batch).view(-1).cpu().tolist())
                t_real.extend(batch.ic50.cpu().tolist())

        _, val_pcc, _ = compute_metrics(v_real, v_pred)
        t_mse, t_pcc, t_r2 = compute_metrics(t_real, t_pred)

        log_msg = f"    [Fold {fold}][Ep {epoch:02d}/{EPOCHS}] Val PCC: {val_pcc:.4f} | Test PCC: {t_pcc:.4f} | Test R2: {t_r2:.4f}"

        if val_pcc > best_pcc:
            best_pcc = val_pcc
            best_test_res = (t_pcc, t_r2, t_mse)
            print(log_msg + "  <-- * New Best *")
            # [修改] 保存模型名称
            torch.save(model.state_dict(), os.path.join(RESULT_DIR, f'GraphDRP_Fold{fold}.pth'))
        else:
            print(log_msg)

    print(f"\n--- Fold {fold} Finished. Best Test PCC: {best_test_res[0]:.4f} | R2: {best_test_res[1]:.4f}")
    final_results.append({
        'Fold': f'Fold {fold}',
        'PCC': best_test_res[0],
        'R2': best_test_res[1],
        'MSE': best_test_res[2]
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
print("FINAL GraphDRP 5-FOLD SUMMARY")
print(df_final)
print("=" * 80)

# [修改] 保存文件名
save_path = os.path.join(RESULT_DIR, 'GraphDRP_Summary.csv')
df_final.to_csv(save_path, index=False)
print(f"✅ 结果已保存至: {save_path}")