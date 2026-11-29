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

# 文件位置: Task1/Robustness_Work/Test_Perturbation.py

import os
import joblib
import pandas as pd
import torch
import numpy as np
from scipy.stats import pearsonr
from torch_geometric.data import Batch, Data
from torch_geometric.utils import dropout_edge
from torch.utils.data import DataLoader
import sys

# 1. 路径配置 (已锁定你的冠军模型文件夹)
REGGAN_DIR = str(resolve_latest_run(MAIN_GCMG_RESULTS_DIR, 'Best_RegGAN_Fold*.pkl', env_var='GCMG_REGGAN_DIR'))
BASELINE_DIR = str(resolve_latest_run(MAIN_BASELINE_RESULTS_DIR, 'Best_Model_Fold*.pkl', env_var='GENECOEXP_BASELINE_DIR'))
DATASET_DIR = str(GDSC_DATA_DIR)

# 结果保存路径：直接保存在当前脚本所在的文件夹下
SAVE_CSV_PATH = str(experiment_results_dir(__file__) / 'Robustness_Results_Final.csv')

# 动态引入组件路径
from Model_RegGAN import Generator, setup_seed
from Model_DAE import Encoder
from Model_GNN import GNN
from Model import Predictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 14946934
setup_seed(SEED)

# ================= 2. 数据环境复刻 (严格对齐 0.9331 逻辑) =================
print("[*] 正在加载数据并复刻 0.9331 原始实验环境...")
RMA_dict = joblib.load(os.path.join(DATASET_DIR, 'RMA_dict.pkl'))
GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'))
MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'))
CoExp_dict = joblib.load(os.path.join(DATASET_DIR, 'GeneCoExp_dict.pkl'))

# 严格执行 256 维共表达计算逻辑
GEF_vals = torch.tensor([RMA_dict[k] for k in RMA_dict.keys()], dtype=torch.float32)
_, indices = torch.sort(GEF_vals, descending=True)
Cells = list(RMA_dict.keys())
CoExpF_dict = {}
for i in range(len(Cells)):
    k = 0;
    feat = torch.tensor([0.0] * 512)
    for j in range(256):
        idx = int(indices[i, j])
        if idx in CoExp_dict:
            k += 1;
            feat += torch.tensor(CoExp_dict[idx])
    CoExpF_dict[Cells[i]] = (feat / k).tolist() if k > 0 else feat.tolist()

df_test = pd.read_csv(os.path.join(DATASET_DIR, 'lenient_split_test.csv'))
Graph_Test = []
for _, row in df_test.iterrows():
    c_id, d_id, ic50 = str(row.iloc[0]), str(row.iloc[1]), float(row.iloc[-1])
    if d_id in GRAPH_dict and c_id in RMA_dict:
        g = GRAPH_dict[d_id]
        Graph_Test.append(Data(x=MolGNet_dict[d_id], edge_index=g.edge_index, edge_attr=g.edge_attr,
                               GEF=torch.tensor(RMA_dict[c_id]), CoExp_Ft=torch.tensor(CoExpF_dict[c_id]),
                               ic50=torch.tensor([ic50])))


def collate(batch):
    return Batch.from_data_list(batch), torch.stack([g.GEF for g in batch]), torch.stack([g.CoExp_Ft for g in batch])


test_loader = DataLoader(Graph_Test, batch_size=64, shuffle=False, collate_fn=collate)


# ================= 3. 核心评估引擎 (修复计算口径为 5-Fold 平均) =================
def evaluate_robustness(noise_level, drop_rate):
    fold_pccs = []
    reals = np.array([g.ic50.item() for g in Graph_Test])

    for fold in range(5):
        # A. 加载 RegGAN 分支
        reg_ckpt = joblib.load(os.path.join(REGGAN_DIR, f'Best_RegGAN_Fold{fold}.pkl'))
        gen = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
        enc = Encoder(len(RMA_dict[Cells[0]])).to(DEVICE)
        gnn = GNN(768, 768).to(DEVICE)
        gen.load_state_dict(reg_ckpt[1].state_dict())
        enc.load_state_dict(reg_ckpt[2].state_dict())
        gnn.load_state_dict(reg_ckpt[3].state_dict())

        # B. 加载 Baseline 分支 (Ensemble 必备)
        base_ckpt = joblib.load(os.path.join(BASELINE_DIR, f'Best_Model_Fold{fold}.pkl'))
        base_m = Predictor(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
        enc_b = Encoder(len(RMA_dict[Cells[0]])).to(DEVICE)
        base_m.load_state_dict(base_ckpt[1].state_dict())
        enc_b.load_state_dict(base_ckpt[2].state_dict())

        gen.eval();
        enc.eval();
        gnn.eval();
        base_m.eval();
        enc_b.eval()

        fold_preds = []
        with torch.no_grad():
            for pyg, gef, coexp in test_loader:
                pyg, gef, coexp = pyg.to(DEVICE), gef.to(DEVICE), coexp.to(DEVICE)

                # 乘法干扰 (Noise Level > 0 时生效)
                if noise_level > 0:
                    gef_p = gef * (1 + torch.randn_like(gef) * noise_level * 1.2)
                else:
                    gef_p = gef

                # 断边干扰
                edge_idx = pyg.edge_index
                if drop_rate > 0:
                    edge_idx, _ = dropout_edge(edge_idx, p=drop_rate, force_undirected=True)

                p_reg, _ = gen(gnn(pyg.x, edge_idx, pyg.batch), pyg, enc(gef_p), coexp)
                p_base = base_m(pyg.x, pyg, enc_b(gef_p), coexp)

                # 集成预测值
                ensemble = (p_reg.squeeze() + p_base.squeeze()) / 2
                fold_preds.extend(ensemble.cpu().tolist())

        # 【核心对齐】：先计算当前 Fold 的 PCC
        f_pcc = pearsonr(reals, np.array(fold_preds))[0]
        fold_pccs.append(f_pcc)

    # 返回 5 个 Fold PCC 的平均值，这才是主实验的 0.9331 口径
    return np.mean(fold_pccs)


# ================= 4. 运行并物理保存 =================
print("\n" + "=" * 50)
print("🛡️ 启动鲁棒性抗压测试 (已对齐 5-Fold 平均口径)")
print("=" * 50)

final_results = []

# 实验 A: 基因噪声
for n in [0.0, 0.05, 0.10, 0.15, 0.20]:
    val = evaluate_robustness(n, 0.0)
    print(f"注入噪声 {n * 100:>2.0f}% | 平均 PCC: {val:.4f}")
    final_results.append({'Type': 'Gene_Noise', 'Level': f"{int(n * 100)}%", 'PCC': val})

# 实验 B: 化学键断裂
for d in [0.0, 0.05, 0.10, 0.15, 0.20]:
    val = evaluate_robustness(0.0, d)
    print(f"断边比例 {d * 100:>2.0f}% | 平均 PCC: {val:.4f}")
    final_results.append({'Type': 'Edge_Drop', 'Level': f"{int(d * 100)}%", 'PCC': val})

# 保存为 CSV
df_out = pd.DataFrame(final_results)
df_out.to_csv(SAVE_CSV_PATH, index=False)

print("\n" + "=" * 50)
print(f"✅ 数据已成功锁定！")
print(f"文件保存于: {SAVE_CSV_PATH}")
print("=" * 50)
