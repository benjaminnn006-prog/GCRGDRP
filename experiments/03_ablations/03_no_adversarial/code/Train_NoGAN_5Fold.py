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

# 文件位置: Task1/Ablation_Work/Train_NoGAN_5Fold.py

import torch.optim as optim
from torch.utils.data import DataLoader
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
import sys

# 引入模型
try:
    # 不需要 Discriminator
    from Model_RegGAN import Generator, setup_seed
    from Model_DAE import Encoder
except ImportError:
    print("❌ 错误：找不到模型文件，请检查 RegGAN_Work 路径。")
    exit()

# ==========================================
# 1. 配置 (NoGAN 专用)
# ==========================================
# 【核心路径】指向你“热启动/单折”做完后的预训练文件
# 请确保这个文件存在！通常在 Task1/PreTrain/PreTrain.pkl
PRETRAIN_PATH = str(PRETRAIN_PATH)

EPOCHS = 80
BATCH_SIZE = 64
# 【关键】因为没有加载成品模型，而是从预训练Encoder开始，学习率要给够
LR_G = 0.0001
SEED = 14946934

TIMESTAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = str(experiment_results_dir(__file__) / f'Run_NoGAN_Fixed_{TIMESTAMP}')
DATASET_DIR = str(GDSC_DATA_DIR)

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

# ==========================================
# 2. 数据处理 (与五折代码完全一致)
# ==========================================
print(f"[*] Loading Data Dictionaries...")
try:
    CoExp_dict = joblib.load(os.path.join(DATASET_DIR, 'GeneCoExp_dict.pkl'))
    GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'))
    RMA_dict = joblib.load(os.path.join(DATASET_DIR, 'RMA_dict.pkl'))
    MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'))
except FileNotFoundError:
    print("❌ 错误：Dataset文件缺失。")
    exit()

# 特征处理
GEF = []
Cells = list(RMA_dict.keys())
for each in Cells: GEF.append(RMA_dict[each])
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


def get_data_for_fold(fold_num):
    print(f"    -> Constructing Data for Fold {fold_num}...")
    df_train_current, df_val_current, df_test = load_fold_dataframes(DATASET_DIR, fold_num)
    def df_to_graphs(df):
        Cell = [str(_) for _ in list(df.iloc[:, 0])]
        Drug = [str(_) for _ in list(df.iloc[:, 1])]
        IC50 = [float(_) for _ in list(df.iloc[:, -1])]
        Graph = []
        for ii in range(len(Cell)):
            if Drug[ii] in GRAPH_dict and Cell[ii] in RMA_dict:
                graph = GRAPH_dict[Drug[ii]]
                graph = Data(x=MolGNet_dict[Drug[ii]], edge_index=graph.edge_index, edge_attr=graph.edge_attr,
                             GEF=torch.tensor(RMA_dict[Cell[ii]], dtype=torch.float32),
                             CoExp_Ft=torch.tensor(CoExpF_dict[Cell[ii]], dtype=torch.float32),
                             ic50=torch.tensor([IC50[ii]], dtype=torch.float32))
                Graph.append(graph)
        return Graph

    return df_to_graphs(df_train_current), df_to_graphs(df_val_current), df_to_graphs(df_test)


def compute_metrics(real, pred):
    y_true, y_pred = np.array(real), np.array(pred)
    mse = mean_squared_error(y_true, y_pred)
    pcc = pearsonr(y_true, y_pred)[0] if len(y_pred) > 1 else 0
    r2 = r2_score(y_true, y_pred)
    return mse, pcc, r2


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 3. No-GAN 主程序
# ==========================================
final_results = []
print("\n" + "=" * 80)
print(f"|  STARTING ABLATION: No-GAN (Clean Start from PreTrained Encoder)")
print("=" * 80)

for fold in range(5):
    print(f"\n>>> [Fold {fold}/4] Training NoGAN...")

    Gtrain, Gval, Gtest = get_data_for_fold(fold)
    my_collate = CollateFn()
    train_loader = DataLoader(MyDataSet(Gtrain), batch_size=BATCH_SIZE, shuffle=True, collate_fn=my_collate)
    val_loader = DataLoader(MyDataSet(Gval), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)
    test_loader = DataLoader(MyDataSet(Gtest), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)

    setup_seed(SEED)

    # -------------------------------------------
    # 【核心逻辑】加载热启动 Encoder，重置 Generator
    # -------------------------------------------
    # 1. 加载 Encoder (特征提取器)
    if os.path.exists(PRETRAIN_PATH):
        print(f"    -> Loading PreTrained Encoder: {PRETRAIN_PATH}")
        try:
            # 兼容可能的保存格式
            loaded_obj = joblib.load(PRETRAIN_PATH)
            if isinstance(loaded_obj, tuple):
                encoder = loaded_obj[0]  # 通常是 (encoder, decoder)
            else:
                encoder = loaded_obj
        except:
            print("    !!! Warning: Load failed, initializing Encoder from scratch.")
            encoder = Encoder()
    else:
        print("    !!! Warning: PreTrain.pkl not found. Initializing Encoder from scratch.")
        encoder = Encoder()

    encoder = encoder.to(DEVICE)

    # 2. 初始化 Generator (全新！不加载 0.93 的权重)
    # 参数需与你的模型定义一致: drug_dim, cell_dim, num_layers, hidden_dims, dropout
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)

    # 3. 定义优化器 (没有 Discriminator)
    # 学习率给到 1e-4，因为要从头训练回归层
    optimizer_G = optim.Adam([{'params': encoder.parameters(), 'lr': 0.5 * LR_G},
                              {'params': generator.parameters()}], lr=LR_G)
    criterion_mse = nn.MSELoss()

    v_real_list = [g.ic50.item() for g in Gval]
    t_real_list = [g.ic50.item() for g in Gtest]

    best_val_pcc = -1.0
    best_test_metrics = (0, 0, 0)

    for epoch in range(EPOCHS):
        generator.train();
        encoder.train()

        for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(train_loader):
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            GeneFt_encoded = encoder(GeneFt)

            # Forward (无 GAN 干扰)
            fake_ic50, _ = generator(pyg_batch.x, pyg_batch, GeneFt_encoded, CoExpFt)

            # Loss (纯回归)
            loss = criterion_mse(torch.squeeze(fake_ic50), pyg_batch.ic50)

            optimizer_G.zero_grad()
            loss.backward()
            optimizer_G.step()

        # 验证
        generator.eval();
        encoder.eval()
        v_pred_curr, t_pred_curr = [], []
        with torch.no_grad():
            for _, (pyg_batch, GeneFt, CoExpFt) in enumerate(val_loader):
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                # 使用当前的 Encoder 和 Generator
                pred, _ = generator(pyg_batch.x, pyg_batch, encoder(GeneFt), CoExpFt)
                v_pred_curr.extend(torch.squeeze(pred).cpu().tolist())
            for _, (pyg_batch, GeneFt, CoExpFt) in enumerate(test_loader):
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                pred, _ = generator(pyg_batch.x, pyg_batch, encoder(GeneFt), CoExpFt)
                t_pred_curr.extend(torch.squeeze(pred).cpu().tolist())

        # 计算指标 (不做集成，直接用当前 epoch 结果，保持纯净)
        _, v_pcc, _ = compute_metrics(v_real_list, v_pred_curr)
        t_mse, t_pcc, t_r2 = compute_metrics(t_real_list, t_pred_curr)

        if v_pcc > best_val_pcc:
            best_val_pcc = v_pcc
            best_test_metrics = (t_mse, t_pcc, t_r2)
            print(f"    Ep {epoch}: Val {v_pcc:.4f} | Test PCC {t_pcc:.4f} (New Best)")

    print(f"--- Fold {fold} Result: {best_test_metrics[1]:.4f}")
    final_results.append({'Fold': fold, 'PCC': best_test_metrics[1], 'R2': best_test_metrics[2]})

# 汇总保存
df_res = pd.DataFrame(final_results)
avg_row = pd.DataFrame([{'Fold': 'Average', 'PCC': df_res['PCC'].mean(), 'R2': df_res['R2'].mean()}])
df_res = pd.concat([df_res, avg_row], ignore_index=True)

save_path = os.path.join(RESULT_DIR, 'NoGAN_Summary.csv')
df_res.to_csv(save_path, index=False)
print(f"✅ No-GAN (Fixed) Done! Results saved to {save_path}")
