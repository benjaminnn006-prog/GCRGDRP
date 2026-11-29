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

# 文件位置: Task1/Sensitivity_Work/Train_Sensitivity.py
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

# 导入 RegGAN 模型组件
from Model_RegGAN import Generator, Discriminator
from Model_DAE import Encoder
from Model_GNN import GNN

# ==========================================
# 1. 核心配置
# ==========================================
# 指向你 GeneCoExp 五折基线结果文件夹
BASELINE_DIR = str(resolve_latest_run(MAIN_BASELINE_RESULTS_DIR, 'Best_Model_Fold*.pkl', env_var='GENECOEXP_BASELINE_DIR'))

# 训练参数
EPOCHS = 120
BATCH_SIZE = 64
LR_G = 1e-5
LR_D = 1e-6
SEED = 14946934

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 全局数据加载 (避免每次跑不同的 lambda 都重新读取硬盘)
# ==========================================
print(f"[*] Loading Data Dictionaries Globally...")
try:
    DATASET_DIR = str(GDSC_DATA_DIR)
    CoExp_dict = joblib.load(os.path.join(DATASET_DIR, 'GeneCoExp_dict.pkl'))
    GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'))
    RMA_dict = joblib.load(os.path.join(DATASET_DIR, 'RMA_dict.pkl'))
    MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'))
except FileNotFoundError:
    print("❌ Error: Dataset files not found. Please check paths.")
    exit()

sample_key = list(RMA_dict.keys())[0]
GENE_DIM = len(RMA_dict[sample_key])
print(f"[*] Detected Gene Dimension: {GENE_DIM}")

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
    df_train_current, df_val_current, df_test = load_fold_dataframes(DATASET_DIR, fold_num)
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

    return df_to_graphs(df_train_current), df_to_graphs(df_val_current), df_to_graphs(df_test)


def setup_seed(seed):
    torch.manual_seed(seed);
    torch.cuda.manual_seed_all(seed);
    np.random.seed(seed)
    import random;
    random.seed(seed)


def compute_metrics(real, pred):
    y_true, y_pred = np.array(real), np.array(pred)
    mse = mean_squared_error(y_true, y_pred)
    pcc = pearsonr(y_true, y_pred)[0] if len(y_pred) > 1 else 0
    r2 = r2_score(y_true, y_pred)
    return mse, pcc, r2


# ==========================================
# 3. 核心训练函数 (封装单次 Lambda 的运行)
# ==========================================
def run_single_lambda(lambda_val, fold=0):
    print(f"\n>>> Starting Training | Fold: {fold} | Lambda (Adv Weight): {lambda_val}")

    pretrained_model_path = os.path.join(BASELINE_DIR, f'Best_Model_Fold{fold}.pkl')
    if not os.path.exists(pretrained_model_path):
        print(f"!!! Error: Pretrained baseline model not found at {pretrained_model_path}")
        return None, None

    Gtrain, Gval, Gtest = get_data_for_fold(fold)
    my_collate = CollateFn()
    train_loader = DataLoader(MyDataSet(Gtrain), batch_size=BATCH_SIZE, shuffle=True, collate_fn=my_collate)
    val_loader = DataLoader(MyDataSet(Gval), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)
    test_loader = DataLoader(MyDataSet(Gtest), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)

    setup_seed(SEED)

    # 初始化模型
    encoder = Encoder(GENE_DIM).to(DEVICE)
    gnn = GNN(in_ch=768, out_ch=768).to(DEVICE)
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
    discriminator = Discriminator(feature_dim=128).to(DEVICE)

    # 加载基线权重
    try:
        checkpoint = joblib.load(pretrained_model_path)
        if isinstance(checkpoint, tuple):
            generator.load_state_dict(checkpoint[1].state_dict())
            encoder.load_state_dict(checkpoint[2].state_dict())
        else:
            generator.load_state_dict(checkpoint.state_dict())
        print("    -> Warm-start: Baseline weights loaded successfully.")
    except Exception as e:
        print(f"!!! Weights load failed: {e}")
        return None, None

    optimizer_G = optim.Adam([
        {'params': encoder.parameters(), 'lr': 0.5 * LR_G},
        {'params': gnn.parameters(), 'lr': LR_G},
        {'params': generator.parameters()}
    ], lr=LR_G)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR_D)
    scheduler_G = torch.optim.lr_scheduler.StepLR(optimizer_G, step_size=30, gamma=0.5)

    criterion_mse = nn.MSELoss()
    criterion_gan = nn.BCEWithLogitsLoss()

    v_real_list = [g.ic50.item() for g in Gval]
    t_real_list = [g.ic50.item() for g in Gtest]

    # 生成基线预测用于 Ensemble
    generator.eval();
    encoder.eval();
    gnn.eval()
    baseline_val_pred, baseline_test_pred = [], []
    with torch.no_grad():
        for pyg_batch, GeneFt, CoExpFt in val_loader:
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            GeneFt_enc = encoder(GeneFt)
            DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
            pred, _ = generator(DrugFt, pyg_batch, GeneFt_enc, CoExpFt)
            baseline_val_pred.extend(torch.squeeze(pred).cpu().tolist())

        for pyg_batch, GeneFt, CoExpFt in test_loader:
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            GeneFt_enc = encoder(GeneFt)
            DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
            pred, _ = generator(DrugFt, pyg_batch, GeneFt_enc, CoExpFt)
            baseline_test_pred.extend(torch.squeeze(pred).cpu().tolist())

    baseline_val_pred = np.array(baseline_val_pred)
    baseline_test_pred = np.array(baseline_test_pred)

    best_val_pcc = -1.0
    best_test_pcc = 0.0

    print("-" * 100)
    print(
        f"{'Ep':^4} | {'G_Loss':^10} | {'D_Loss':^10} | {'Val PCC':^9} | {'Test PCC':^9} | {'Best Val':^9} | {'State':^6}")
    print("-" * 100)

    # 训练循环
    for epoch in range(EPOCHS):
        generator.train();
        encoder.train();
        discriminator.train();
        gnn.train()

        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        batch_count = 0

        for pyg_batch, GeneFt, CoExpFt in train_loader:
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)

            GeneFt_encoded = encoder(GeneFt)
            DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
            fake_ic50, feat = generator(DrugFt, pyg_batch, GeneFt_encoded, CoExpFt)
            real_ic50 = pyg_batch.ic50.unsqueeze(1)

            # 更新 D
            optimizer_D.zero_grad()
            real_labels = torch.ones_like(fake_ic50) * 0.9
            fake_labels = torch.zeros_like(fake_ic50) * 0.1
            d_loss = (criterion_gan(discriminator(feat.detach(), real_ic50), real_labels) +
                      criterion_gan(discriminator(feat.detach(), fake_ic50.detach()), fake_labels)) / 2
            d_loss.backward()
            optimizer_D.step()

            # 更新 G
            optimizer_G.zero_grad()
            mse_loss = criterion_mse(torch.squeeze(fake_ic50), pyg_batch.ic50)
            adv_loss = criterion_gan(discriminator(feat, fake_ic50), torch.ones_like(fake_ic50))

            # 【核心逻辑】：应用动态传入的 lambda_val
            total_loss = mse_loss + lambda_val * adv_loss

            total_loss.backward()
            optimizer_G.step()

            epoch_g_loss += total_loss.item()
            epoch_d_loss += d_loss.item()
            batch_count += 1

        scheduler_G.step()

        # 计算当前 epoch 的平均 loss
        avg_g_loss = epoch_g_loss / batch_count
        avg_d_loss = epoch_d_loss / batch_count

        # 验证评估
        generator.eval();
        encoder.eval();
        gnn.eval()
        v_pred_curr, t_pred_curr = [], []

        with torch.no_grad():
            for pyg_batch, GeneFt, CoExpFt in val_loader:
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                GeneFt_enc = encoder(GeneFt)
                DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
                pred, _ = generator(DrugFt, pyg_batch, GeneFt_enc, CoExpFt)
                v_pred_curr.extend(torch.squeeze(pred).cpu().tolist())

            for pyg_batch, GeneFt, CoExpFt in test_loader:
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                GeneFt_enc = encoder(GeneFt)
                DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
                pred, _ = generator(DrugFt, pyg_batch, GeneFt_enc, CoExpFt)
                t_pred_curr.extend(torch.squeeze(pred).cpu().tolist())

        v_pred_ensemble = (np.array(v_pred_curr) + baseline_val_pred) / 2
        t_pred_ensemble = (np.array(t_pred_curr) + baseline_test_pred) / 2

        _, v_pcc, _ = compute_metrics(v_real_list, v_pred_ensemble)
        _, t_pcc, _ = compute_metrics(t_real_list, t_pred_ensemble)

        is_best = False
        if v_pcc > best_val_pcc:
            best_val_pcc = v_pcc
            best_test_pcc = t_pcc
            is_best = True

        best_mark = "BEST" if is_best else ""

        # 每个 Epoch 打印完整的监测数据
        print(
            f"{epoch:>4d} | {avg_g_loss:>10.4f} | {avg_d_loss:>10.4f} | {v_pcc:>9.4f} | {t_pcc:>9.4f} | {best_val_pcc:>9.4f} | {best_mark:^6}")

    # 释放内存，防止后续 OOM
    del generator, discriminator, encoder, gnn
    torch.cuda.empty_cache()

    print("-" * 100)
    print(f"    -> [Fold 0 Done] Best Val PCC: {best_val_pcc:.4f} | Corresponding Test PCC: {best_test_pcc:.4f}")
    return best_val_pcc, best_test_pcc


# ==========================================
# 4. 自动化执行逻辑
# ==========================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("STARTING SENSITIVITY ANALYSIS (Fold 0 Only)")
    print("=" * 60)

    # 待测试的参数列表
    lambda_list = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
    results = []

    for lam in lambda_list:
        val_pcc, test_pcc = run_single_lambda(lambda_val=lam, fold=0)

        if test_pcc is not None:
            results.append({
                'Lambda': lam,
                'Val_PCC': val_pcc,
                'Test_PCC': test_pcc
            })

    # 保存结果为 CSV
    df = pd.DataFrame(results)
    save_path = os.path.join(BASE_DIR, "Sensitivity_Results.csv")
    df.to_csv(save_path, index=False)

    print("\n" + "=" * 60)
    print(f"🎉 All tests completed! Results saved to:\n{save_path}")
    print("=" * 60)