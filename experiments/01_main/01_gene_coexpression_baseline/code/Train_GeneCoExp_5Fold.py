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

# 文件位置: Task1/GeneCoExp_Work/Train_GeneCoExp_5Fold.py
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import os
import datetime
import joblib
import pandas as pd
import torch.nn as nn
import torch
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score, mean_squared_error
from torch_geometric.data import Batch, Data, Dataset
from abc import ABC

# 导入模型组件
from Model import Predictor
from Model_DAE import Encoder, ldim
from Model_MHA import MultiHeadAttentionLayer

# ==========================================
# 1. 全局配置
# ==========================================
EPOCHS = 100
BATCH_SIZE = 64
LR = 1e-05
SEED = 14946934
DROPOUT_RATE = 0.3
FC_LAYER_DIM = [256, 128, 1, 1, 1, 1]
FC_LAYER_NUM = 3
HEADS = None
EMBEDDING_DIM = None

# 路径设置
TIMESTAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = str(experiment_results_dir(__file__) / f'Run_5Fold_GeneCoExp_{TIMESTAMP}')

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

# ==========================================
# 2. 数据处理 (防泄露版)
# ==========================================
print(f"[*] Loading Data Dictionaries...")
DATASET_DIR = str(GDSC_DATA_DIR)
CoExp_dict = joblib.load(os.path.join(DATASET_DIR, 'GeneCoExp_dict.pkl'))
GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'))
RMA_dict = joblib.load(os.path.join(DATASET_DIR, 'RMA_dict.pkl'))
MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'))

# 预处理特征
print(f"[*] Pre-processing Features...")
GEF = []
Cells = list(RMA_dict.keys())
for each in Cells:
    GEF.append(RMA_dict[each])
GEF = torch.tensor(GEF, dtype=torch.float32)
values, indices = torch.sort(GEF, descending=True)
CoExpF_dict = dict()
gene_add_num = 256

for i in range(len(Cells)):
    k = 0
    feature = torch.tensor([0.0] * 512, dtype=torch.float32)
    for j in range(gene_add_num):
        idx = int(indices[i, j])
        if idx in CoExp_dict:
            k += 1
            feature += torch.tensor(CoExp_dict[idx], dtype=torch.float32)
    if k > 0:
        feature = (feature / k).tolist()
    else:
        feature = feature.tolist()
    CoExpF_dict[Cells[i]] = feature


class MyDataSet(Dataset, ABC):
    def __init__(self, graphs): self._graphs = graphs

    def __getitem__(self, idx): return self._graphs[idx]

    def __len__(self): return len(self._graphs)


class CollateFn:
    def __init__(self, follow_batch=None, exclude_keys=None):
        self.follow_batch = follow_batch;
        self.exclude_keys = exclude_keys

    def __call__(self, batch):
        pyg_list = [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, ic50=g.ic50) for g in batch]
        pyg_batch = Batch.from_data_list(pyg_list, self.follow_batch, self.exclude_keys)
        GeneFt = torch.stack([g.GEF for g in batch])
        CoExpFt = torch.stack([g.CoExp_Ft for g in batch])
        return pyg_batch, GeneFt, CoExpFt


# [关键修复] 数据集构建逻辑
def get_data_for_fold(fold_num):
    print(f"    -> Constructing Data for Fold {fold_num}...")

    # 路径
    df_train_current, df_val_current, df_test = load_fold_dataframes(DATASET_DIR, fold_num)
    print(
        f"       Train: {len(df_train_current)} | "
        f"Validation: {len(df_val_current)} | Test: {len(df_test)}")

    # 转 Graph
    def df_to_graphs(df):
        Cell = [str(_) for _ in list(df.iloc[:, 0])]
        Drug = [str(_) for _ in list(df.iloc[:, 1])]
        IC50 = [float(_) for _ in list(df.iloc[:, -1])]
        Graph = []
        for ii in range(len(Cell)):
            if Drug[ii] in GRAPH_dict and Cell[ii] in RMA_dict:
                graph = GRAPH_dict[Drug[ii]]
                x, edge_index, edge_attr = MolGNet_dict[Drug[ii]], graph.edge_index, graph.edge_attr
                graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                             GEF=torch.tensor(RMA_dict[Cell[ii]], dtype=torch.float32),
                             CoExp_Ft=torch.tensor(CoExpF_dict[Cell[ii]], dtype=torch.float32),
                             ic50=torch.tensor([IC50[ii]], dtype=torch.float32))
                Graph.append(graph)
        return Graph

    Gtrain = df_to_graphs(df_train_current)
    Gval = df_to_graphs(df_val_current)
    Gtest = df_to_graphs(df_test)
    return Gtrain, Gval, Gtest


# ==========================================
# 3. 训练主程序
# ==========================================
def setup_seed(seed):
    torch.manual_seed(seed);
    torch.cuda.manual_seed_all(seed);
    np.random.seed(seed);
    import random;
    random.seed(seed)


def compute_metrics(real, pred):
    y_true, y_pred = np.array(real), np.array(pred)
    mse = mean_squared_error(y_true, y_pred)
    pcc = pearsonr(y_true, y_pred)[0] if len(y_pred) > 1 else 0
    r2 = r2_score(y_true, y_pred)
    return mse, pcc, r2


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
final_results = []

print("\n" + "=" * 60);
print("STARTING 5-FOLD CROSS VALIDATION (FIXED)");
print("=" * 60)

for fold in range(5):
    print(f"\n>>> [Fold {fold}/4] Initializing...")

    Gtrain, Gval, Gtest = get_data_for_fold(fold)
    my_collate = CollateFn()
    train_loader = DataLoader(MyDataSet(Gtrain), batch_size=BATCH_SIZE, shuffle=True, collate_fn=my_collate)
    val_loader = DataLoader(MyDataSet(Gval), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)
    test_loader = DataLoader(MyDataSet(Gtest), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)

    setup_seed(SEED)
    pretrain_path = str(PRETRAIN_PATH)
    encoder, _ = joblib.load(pretrain_path)
    encoder = encoder.to(DEVICE)
    model = Predictor(EMBEDDING_DIM, HEADS, FC_LAYER_NUM, FC_LAYER_DIM, DROPOUT_RATE).to(DEVICE)
    optimizer = optim.Adam([{'params': encoder.parameters(), 'lr': 0.5 * LR}, {'params': model.parameters()}], lr=LR)
    loss_func = nn.MSELoss()

    best_val_pcc = -1.0
    best_test_metrics = (0, 0, 0)
    fold_save_path = os.path.join(RESULT_DIR, f'Best_Model_Fold{fold}.pkl')

    print(f"    -> Training for {EPOCHS} epochs...")
    print(
        f"{'Epoch':^5} | {'Time':^6} | {'Tr Loss':^9} | {'Val PCC':^8} | {'Test PCC':^8} | {'Test R2':^8} | {'Status':^8}")
    print("-" * 75)

    for epoch in range(EPOCHS):
        start_time = time.time()

        model.train();
        encoder.train()
        train_loss = 0
        for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(train_loader):
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            GeneFt = encoder(GeneFt)
            pred = model(pyg_batch.x, pyg_batch, GeneFt, CoExpFt)
            loss = loss_func(torch.squeeze(pred), pyg_batch.ic50)
            optimizer.zero_grad();
            loss.backward();
            optimizer.step()
            train_loss += loss.detach().item()
        train_loss /= len(train_loader)

        model.eval();
        encoder.eval()
        v_real, v_pred = [], []
        with torch.no_grad():
            for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(val_loader):
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                GeneFt = encoder(GeneFt)
                pred = model(pyg_batch.x, pyg_batch, GeneFt, CoExpFt)
                v_real.extend(pyg_batch.ic50.cpu().tolist());
                v_pred.extend(torch.squeeze(pred).cpu().tolist())
        _, v_pcc, _ = compute_metrics(v_real, v_pred)

        t_real, t_pred = [], []
        with torch.no_grad():
            for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(test_loader):
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                GeneFt = encoder(GeneFt)
                pred = model(pyg_batch.x, pyg_batch, GeneFt, CoExpFt)
                t_real.extend(pyg_batch.ic50.cpu().tolist());
                t_pred.extend(torch.squeeze(pred).cpu().tolist())
        t_mse, t_pcc, t_r2 = compute_metrics(t_real, t_pred)

        is_best = False
        if v_pcc > best_val_pcc:
            best_val_pcc = v_pcc
            best_test_metrics = (t_mse, t_pcc, t_r2)
            is_best = True
            joblib.dump((epoch, model, encoder, {'real': t_real, 'pred': t_pred}), fold_save_path)

        end_time = time.time()
        best_mark = "BEST" if is_best else ""
        print(
            f"{epoch:03d}   | {end_time - start_time:5.1f}s | {train_loss:.5f}   | {v_pcc:.4f}   | {t_pcc:.4f}   | {t_r2:.4f}   | {best_mark:^8}")

    print("-" * 75)
    print(f"    [Fold {fold}] Best Val PCC: {best_val_pcc:.4f} -> Test PCC: {best_test_metrics[1]:.4f}")
    final_results.append(
        {'Fold': fold, 'Val_PCC': best_val_pcc, 'Test_PCC': best_test_metrics[1], 'Test_R2': best_test_metrics[2]})

print("\n" + "=" * 60);
print("FINAL SUMMARY");
print("=" * 60)
df_res = pd.DataFrame(final_results)
print(df_res)
print(f"Average Test PCC: {df_res['Test_PCC'].mean():.4f}")
summary_path = os.path.join(RESULT_DIR, '5Fold_Summary.csv')
df_res.to_csv(summary_path, index=False)
