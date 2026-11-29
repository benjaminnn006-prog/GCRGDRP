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

# 文件位置: Task1/Ablation_Work/Train_NoGene_5Fold.py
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
from Model_RegGAN import Generator, Discriminator, setup_seed
from Model_DAE import Encoder

# ================= 配置 =================
BASELINE_DIR = str(resolve_latest_run(MAIN_BASELINE_RESULTS_DIR, 'Best_Model_Fold*.pkl', env_var='GENECOEXP_BASELINE_DIR'))
EPOCHS = 80
BATCH_SIZE = 64
LR_G = 1e-6
LR_D = 1e-6
LAMBDA_ADV = 0.001
SEED = 14946934

TIMESTAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = str(experiment_results_dir(__file__) / f'Run_NoGene_{TIMESTAMP}')
DATASET_DIR = str(GDSC_DATA_DIR)
if not os.path.exists(RESULT_DIR): os.makedirs(RESULT_DIR)

# ================= 数据加载 (有修改) =================
print(f"[*] Loading Data...")
CoExp_dict = joblib.load(os.path.join(DATASET_DIR, 'GeneCoExp_dict.pkl'))
GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'))
RMA_dict = joblib.load(os.path.join(DATASET_DIR, 'RMA_dict.pkl'))
MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'))

# ... (保留 GEF/CoExpF_dict 的计算逻辑，为了获取维度信息)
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
    # (省略重复的读取CSV代码，逻辑保持一致)
    df_train_current, df_val_current, df_test = load_fold_dataframes(DATASET_DIR, fold_num)
    def df_to_graphs(df):
        Cell = [str(_) for _ in list(df.iloc[:, 0])]
        Drug = [str(_) for _ in list(df.iloc[:, 1])]
        IC50 = [float(_) for _ in list(df.iloc[:, -1])]
        Graph = []
        for ii in range(len(Cell)):
            if Drug[ii] in GRAPH_dict and Cell[ii] in RMA_dict:
                graph = GRAPH_dict[Drug[ii]]

                # 获取真实数据，仅仅为了拿到正确的 Shape
                real_gef = torch.tensor(RMA_dict[Cell[ii]], dtype=torch.float32)
                real_coexp = torch.tensor(CoExpF_dict[Cell[ii]], dtype=torch.float32)

                # 【消融核心】用随机噪声替代真实特征！
                # 使用 torch.randn_like 生成同样形状的随机数
                fake_gef = torch.randn_like(real_gef)
                fake_coexp = torch.randn_like(real_coexp)

                graph = Data(x=MolGNet_dict[Drug[ii]], edge_index=graph.edge_index, edge_attr=graph.edge_attr,
                             GEF=fake_gef,  # <--- 假的
                             CoExp_Ft=fake_coexp,  # <--- 假的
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

# ================= 主程序 (NoGene - With GAN) =================
final_results = []
print("\n" + "=" * 80)
print(f"|  STARTING ABLATION: No-Gene (Randomized Features)")
print("=" * 80)

for fold in range(5):
    print(f"\n>>> [Fold {fold}/4] Training NoGene...")
    # 依然加载预训练权重，验证模型是否依赖真实特征
    pretrained_model_path = os.path.join(BASELINE_DIR, f'Best_Model_Fold{fold}.pkl')
    if not os.path.exists(pretrained_model_path): continue

    Gtrain, Gval, Gtest = get_data_for_fold(fold)
    my_collate = CollateFn()
    train_loader = DataLoader(MyDataSet(Gtrain), batch_size=BATCH_SIZE, shuffle=True, collate_fn=my_collate)
    val_loader = DataLoader(MyDataSet(Gval), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)
    test_loader = DataLoader(MyDataSet(Gtest), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)

    setup_seed(SEED)
    pretrain_path = str(PRETRAIN_PATH)
    encoder, _ = joblib.load(pretrain_path)
    encoder = encoder.to(DEVICE)
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
    discriminator = Discriminator(feature_dim=128).to(DEVICE)

    try:
        checkpoint = joblib.load(pretrained_model_path)
        if isinstance(checkpoint, tuple):
            generator.load_state_dict(checkpoint[1].state_dict())
            encoder.load_state_dict(checkpoint[2].state_dict())
        else:
            generator.load_state_dict(checkpoint.state_dict())
    except:
        pass

    # 生成基线预测 (注意：这里的基线也是基于噪声输入的！效果应该很差)
    generator.eval()
    baseline_val_pred, baseline_test_pred = [], []
    with torch.no_grad():
        for _, (pyg_batch, GeneFt, CoExpFt) in enumerate(val_loader):
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            pred, _ = generator(pyg_batch.x, pyg_batch, encoder(GeneFt), CoExpFt)
            baseline_val_pred.extend(torch.squeeze(pred).cpu().tolist())
        for _, (pyg_batch, GeneFt, CoExpFt) in enumerate(test_loader):
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            pred, _ = generator(pyg_batch.x, pyg_batch, encoder(GeneFt), CoExpFt)
            baseline_test_pred.extend(torch.squeeze(pred).cpu().tolist())
    baseline_val_pred = np.array(baseline_val_pred)
    baseline_test_pred = np.array(baseline_test_pred)

    optimizer_G = optim.Adam([{'params': encoder.parameters(), 'lr': 0.5 * LR_G},
                              {'params': generator.parameters()}], lr=LR_G)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR_D)
    criterion_mse = nn.MSELoss()
    criterion_gan = nn.BCEWithLogitsLoss()

    v_real_list = [g.ic50.item() for g in Gval]
    t_real_list = [g.ic50.item() for g in Gtest]
    best_val_pcc = -1.0
    best_test_metrics = (0, 0, 0)

    for epoch in range(EPOCHS):
        generator.train();
        encoder.train();
        discriminator.train()

        for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(train_loader):
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            GeneFt_encoded = encoder(GeneFt)
            fake_ic50, feat = generator(pyg_batch.x, pyg_batch, GeneFt_encoded, CoExpFt)

            # D
            optimizer_D.zero_grad()
            real_labels = torch.ones_like(fake_ic50) * 0.9
            fake_labels = torch.zeros_like(fake_ic50) * 0.1
            d_loss = (criterion_gan(discriminator(feat.detach(), pyg_batch.ic50.unsqueeze(1)), real_labels) +
                      criterion_gan(discriminator(feat.detach(), fake_ic50.detach()), fake_labels)) / 2
            d_loss.backward()
            optimizer_D.step()

            # G
            optimizer_G.zero_grad()
            mse_loss = criterion_mse(torch.squeeze(fake_ic50), pyg_batch.ic50)
            adv_loss = criterion_gan(discriminator(feat, fake_ic50), torch.ones_like(fake_ic50))
            (mse_loss + LAMBDA_ADV * adv_loss).backward()
            optimizer_G.step()

        # Eval
        generator.eval();
        encoder.eval()
        v_pred_curr, t_pred_curr = [], []
        with torch.no_grad():
            for _, (pyg_batch, GeneFt, CoExpFt) in enumerate(val_loader):
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                pred, _ = generator(pyg_batch.x, pyg_batch, encoder(GeneFt), CoExpFt)
                v_pred_curr.extend(torch.squeeze(pred).cpu().tolist())
            for _, (pyg_batch, GeneFt, CoExpFt) in enumerate(test_loader):
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                pred, _ = generator(pyg_batch.x, pyg_batch, encoder(GeneFt), CoExpFt)
                t_pred_curr.extend(torch.squeeze(pred).cpu().tolist())

        v_pred_ens = (np.array(v_pred_curr) + baseline_val_pred) / 2
        t_pred_ens = (np.array(t_pred_curr) + baseline_test_pred) / 2
        _, v_pcc, _ = compute_metrics(v_real_list, v_pred_ens)
        t_mse, t_pcc, t_r2 = compute_metrics(t_real_list, t_pred_ens)

        if v_pcc > best_val_pcc:
            best_val_pcc = v_pcc
            best_test_metrics = (t_mse, t_pcc, t_r2)
            print(f"    Ep {epoch}: Val {v_pcc:.4f} | Test PCC {t_pcc:.4f} (Best)")

    print(f"--- Fold {fold} Result: {best_test_metrics[1]:.4f}")
    final_results.append({'Fold': fold, 'PCC': best_test_metrics[1], 'R2': best_test_metrics[2]})

df_res = pd.DataFrame(final_results)
avg_row = pd.DataFrame([{'Fold': 'Average', 'PCC': df_res['PCC'].mean(), 'R2': df_res['R2'].mean()}])
df_res = pd.concat([df_res, avg_row], ignore_index=True)
df_res.to_csv(os.path.join(RESULT_DIR, 'NoGene_Summary.csv'), index=False)
print("✅ No-Gene Done!")
