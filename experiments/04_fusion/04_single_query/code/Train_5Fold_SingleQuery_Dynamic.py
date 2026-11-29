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

import argparse
import datetime
import os
import sys
from abc import ABC

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data, Dataset

from Model_DAE import Encoder
from Model_GNN import GNN
from Model_RegGAN_SingleQuery import Discriminator, Generator

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['expr', 'coexp'], required=True)
args = parser.parse_args()
QUERY_MODE = args.mode
MODE_NAME = 'ExprOnly' if QUERY_MODE == 'expr' else 'CoExpOnly'

EPOCHS = 120
BATCH_SIZE = 64
LR_G = 1e-5
LR_D = 1e-6
LAMBDA_ADV = 0.005
SEED = 14946934

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = str(GDSC_DATA_DIR)
RESULT_DIR = str(experiment_results_dir(__file__) / f"Run_5Fold_{MODE_NAME}_NoEnsemble_{TIMESTAMP}")
os.makedirs(RESULT_DIR, exist_ok=True)


BASELINE_DIR = str(resolve_latest_run(MAIN_BASELINE_RESULTS_DIR, 'Best_Model_Fold*.pkl', env_var='GENECOEXP_BASELINE_DIR'))

print(f"[*] Running single-query mode: {QUERY_MODE}")
print(f"[*] Baseline Directory: {BASELINE_DIR}")
print(f"[*] Loading Data Dictionaries from {DATASET_DIR}...")
CoExp_dict = joblib.load(os.path.join(DATASET_DIR, "GeneCoExp_dict.pkl"))
GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, "GRAPH_dict.pkl"))
RMA_dict = joblib.load(os.path.join(DATASET_DIR, "RMA_dict.pkl"))
MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, "MolGNet_dict.pkl"))
sample_key = list(RMA_dict.keys())[0]
GENE_DIM = len(RMA_dict[sample_key])

GEF = []
Cells = list(RMA_dict.keys())
for each in Cells:
    GEF.append(RMA_dict[each])
GEF = torch.tensor(GEF, dtype=torch.float32)
_, indices = torch.sort(GEF, descending=True)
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
    def __init__(self, graphs):
        self._graphs = graphs

    def __getitem__(self, idx):
        return self._graphs[idx]

    def __len__(self):
        return len(self._graphs)


class CollateFn:
    def __init__(self, follow_batch=None, exclude_keys=None):
        self.follow_batch = follow_batch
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
                Graph.append(
                    Data(
                        x=MolGNet_dict[Drug[ii]],
                        edge_index=graph.edge_index,
                        edge_attr=graph.edge_attr,
                        GEF=torch.tensor(RMA_dict[Cell[ii]], dtype=torch.float32),
                        CoExp_Ft=torch.tensor(CoExpF_dict[Cell[ii]], dtype=torch.float32),
                        ic50=torch.tensor([IC50[ii]], dtype=torch.float32),
                    )
                )
        return Graph

    return df_to_graphs(df_train_current), df_to_graphs(df_val_current), df_to_graphs(df_test)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random

    random.seed(seed)


def compute_metrics(real, pred):
    y_true, y_pred = np.array(real), np.array(pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    pcc = pearsonr(y_true, y_pred)[0] if len(y_pred) > 1 else 0
    r2 = r2_score(y_true, y_pred)
    return pcc, r2, rmse, mse


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

final_results = []
print("\n" + "=" * 84)
print(f"|  STARTING 5-FOLD SINGLE-QUERY ATTENTION STUDY ({MODE_NAME})")
print("=" * 84)

for fold in range(5):
    print(f"\n>>> [Fold {fold}/4] Preparing Data and Model...")
    pretrained_model_path = os.path.join(BASELINE_DIR, f"Best_Model_Fold{fold}.pkl")

    Gtrain, Gval, Gtest = get_data_for_fold(fold)
    my_collate = CollateFn()
    train_loader = DataLoader(MyDataSet(Gtrain), batch_size=BATCH_SIZE, shuffle=True, collate_fn=my_collate)
    val_loader = DataLoader(MyDataSet(Gval), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)
    test_loader = DataLoader(MyDataSet(Gtest), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)

    setup_seed(SEED)
    encoder = Encoder(GENE_DIM).to(DEVICE)
    gnn = GNN(in_ch=768, out_ch=768).to(DEVICE)
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3, query_mode=QUERY_MODE).to(DEVICE)
    discriminator = Discriminator(feature_dim=128).to(DEVICE)

    try:
        checkpoint = joblib.load(pretrained_model_path)
        if isinstance(checkpoint, tuple):
            generator.load_state_dict(checkpoint[1].state_dict(), strict=False)
            encoder.load_state_dict(checkpoint[2].state_dict())
        else:
            generator.load_state_dict(checkpoint.state_dict(), strict=False)
        print("    -> Warm-start: baseline weights loaded.")
    except Exception as e:
        print(f"    -> Warm-start skipped: {e}")

    optimizer_G = optim.Adam(
        [
            {"params": encoder.parameters(), "lr": 0.5 * LR_G},
            {"params": gnn.parameters(), "lr": LR_G},
            {"params": generator.parameters()},
        ],
        lr=LR_G,
    )
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR_D)
    scheduler_G = torch.optim.lr_scheduler.StepLR(optimizer_G, step_size=30, gamma=0.5)
    criterion_mse = nn.MSELoss()
    criterion_gan = nn.BCEWithLogitsLoss()

    v_real_list = [g.ic50.item() for g in Gval]
    t_real_list = [g.ic50.item() for g in Gtest]
    best_val_pcc = -1.0
    best_test_metrics = (0, 0, 0, 0)

    print("-" * 90)
    print(f"{'Ep':^4} | {'Val PCC':^8} | {'Test PCC':^8} | {'Test R2':^8} | {'Test RMSE':^9} | {'State':^8}")
    print("-" * 90)

    for epoch in range(EPOCHS):
        generator.train()
        encoder.train()
        discriminator.train()
        gnn.train()

        for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(train_loader):
            print(f"\r    [Training] Epoch {epoch:03d} - Batch {it + 1}/{len(train_loader)} processing...", end="")
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            GeneFt_encoded = encoder(GeneFt)
            DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)

            optimizer_D.zero_grad()
            fake_ic50_D, feat_D, _ = generator(DrugFt.detach(), pyg_batch, GeneFt_encoded.detach(), CoExpFt.detach())
            real_ic50 = pyg_batch.ic50.unsqueeze(1)
            d_loss = (
                criterion_gan(discriminator(feat_D.detach(), real_ic50), torch.ones_like(fake_ic50_D) * 0.9)
                + criterion_gan(
                    discriminator(feat_D.detach(), fake_ic50_D.detach()), torch.zeros_like(fake_ic50_D) * 0.1
                )
            ) / 2
            d_loss.backward()
            optimizer_D.step()

            optimizer_G.zero_grad()
            fake_ic50_G, feat_G, _ = generator(DrugFt, pyg_batch, GeneFt_encoded, CoExpFt)
            mse_loss = criterion_mse(torch.squeeze(fake_ic50_G), pyg_batch.ic50)
            adv_loss = criterion_gan(discriminator(feat_G, fake_ic50_G), torch.ones_like(fake_ic50_G))
            total_loss = mse_loss + LAMBDA_ADV * adv_loss
            total_loss.backward()
            optimizer_G.step()
        scheduler_G.step()

        generator.eval()
        encoder.eval()
        gnn.eval()
        v_pred_curr = []
        t_pred_curr = []
        with torch.no_grad():
            for pyg_batch, GeneFt, CoExpFt in val_loader:
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                pred, _, _ = generator(
                    gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch), pyg_batch, encoder(GeneFt), CoExpFt
                )
                v_pred_curr.extend(torch.squeeze(pred).cpu().tolist())
            for pyg_batch, GeneFt, CoExpFt in test_loader:
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                pred, _, _ = generator(
                    gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch), pyg_batch, encoder(GeneFt), CoExpFt
                )
                t_pred_curr.extend(torch.squeeze(pred).cpu().tolist())

        v_pcc, _, _, _ = compute_metrics(v_real_list, np.array(v_pred_curr))
        t_pcc, t_r2, t_rmse, t_mse = compute_metrics(t_real_list, np.array(t_pred_curr))

        best_mark = ""
        if v_pcc > best_val_pcc:
            best_val_pcc = v_pcc
            best_test_metrics = (t_pcc, t_r2, t_rmse, t_mse)
            best_mark = "BEST"
            joblib.dump(
                {
                    "epoch": epoch,
                    "query_mode": QUERY_MODE,
                    "generator": generator.state_dict(),
                    "encoder": encoder.state_dict(),
                    "gnn": gnn.state_dict(),
                    "test_real": t_real_list,
                    "test_pred": np.array(t_pred_curr),
                },
                os.path.join(RESULT_DIR, f"Best_{MODE_NAME}_NoEnsemble_Fold{fold}.pkl"),
            )

        print(f"\r{epoch:04d} | {v_pcc:.4f}   | {t_pcc:.4f}   | {t_r2:.4f}   | {t_rmse:.4f}    | {best_mark}")

    final_results.append(
        {
            "Fold": fold,
            "Val_PCC": best_val_pcc,
            "Test_PCC": best_test_metrics[0],
            "Test_R2": best_test_metrics[1],
            "Test_RMSE": best_test_metrics[2],
            "Test_MSE": best_test_metrics[3],
        }
    )

print("\n" + "=" * 60)
print(f"FINAL {MODE_NAME.upper()} 5-FOLD SUMMARY")
print("=" * 60)
df_res = pd.DataFrame(final_results)
avg_val = df_res["Val_PCC"].mean()
avg_pcc = df_res["Test_PCC"].mean()
avg_r2 = df_res["Test_R2"].mean()
avg_rmse = df_res["Test_RMSE"].mean()
avg_mse = df_res["Test_MSE"].mean()

avg_row = pd.DataFrame(
    [
        {
            "Fold": "Average",
            "Val_PCC": avg_val,
            "Test_PCC": avg_pcc,
            "Test_R2": avg_r2,
            "Test_RMSE": avg_rmse,
            "Test_MSE": avg_mse,
        }
    ]
)
df_res = pd.concat([df_res, avg_row], ignore_index=True)

print(df_res)
print("-" * 60)
print(f"Average Test PCC  : {avg_pcc:.4f}")
print(f"Average Test R2   : {avg_r2:.4f}")
print(f"Average Test RMSE : {avg_rmse:.4f}")
print("=" * 60)
summary_path = os.path.join(RESULT_DIR, f"5Fold_{MODE_NAME}_Summary.csv")
df_res.to_csv(summary_path, index=False)
print(f"[*] Summary saved to: {summary_path}")

