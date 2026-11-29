# ---- Task1_Server shared paths and corrected split loader ----
import sys as _sys
import importlib as _importlib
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

# 文件位置: Task1/RegGAN_Work/Train_RegGAN_5Fold_Optimized.py
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import os
import datetime
import argparse
import re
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
from Model_RegGAN import Generator, Discriminator, setup_seed
from Model_DAE import Encoder
# 确保你已经有了修改过（去掉了 pooling）的 Model_GNN.py
from Model_GNN import GNN

# ==========================================
# 1. 核心配置
# ==========================================
# [请确认] 指向你 GeneCoExp 五折基线结果文件夹
BASELINE_DIR = str(resolve_latest_run(MAIN_BASELINE_RESULTS_DIR, 'Best_Model_Fold*.pkl', env_var='GENECOEXP_BASELINE_DIR'))
BASELINE_CODE_DIR = _PROJECT_ROOT / 'experiments' / '01_main' / '01_gene_coexpression_baseline' / 'code'


def load_gene_coexpression_checkpoint(checkpoint_path):
    """Load a baseline checkpoint with the module path used when it was saved."""
    if not BASELINE_CODE_DIR.exists():
        raise FileNotFoundError(f"GeneCoExp code directory not found: {BASELINE_CODE_DIR}")

    baseline_code_dir = str(BASELINE_CODE_DIR)
    if baseline_code_dir not in _sys.path:
        _sys.path.insert(0, baseline_code_dir)

    # The baseline stores a Predictor instance whose pickle path is ``Model.Predictor``.
    # Register that module before deserialization so checkpoint loading is portable.
    _importlib.import_module('Model')
    return joblib.load(checkpoint_path)

# 文献基准
LIT_TARGET_PCC = 0.9406
LIT_TARGET_R2 = 0.8848

# 训练参数
parser = argparse.ArgumentParser(description='Train corrected-split GCMG-DRP.')
parser.add_argument('--fold', type=int, choices=range(5), default=None,
                    help='Train one fold only; omit for sequential five-fold mode.')
parser.add_argument('--run-id', default=None,
                    help='Shared result identifier for Slurm-array aggregation.')
parser.add_argument('--epochs', type=int, default=120)
ARGS = parser.parse_args()

if ARGS.epochs < 1:
    raise ValueError('--epochs must be positive.')

EPOCHS = ARGS.epochs
BATCH_SIZE = 64
LR_G = 1e-5
LR_D = 1e-6
LAMBDA_ADV = 0.005
SEED = 14946934

# 路径设置
TIMESTAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
RUN_ID = re.sub(r'[^A-Za-z0-9._-]+', '_', ARGS.run_id or TIMESTAMP).strip('._-')
if not RUN_ID:
    raise ValueError('--run-id must contain at least one letter or number.')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = str(experiment_results_dir(__file__) / f'Run_5Fold_RegGAN_Optimized_{RUN_ID}')

os.makedirs(RESULT_DIR, exist_ok=True)

# ==========================================
# 2. 数据处理
# ==========================================
print(f"[*] Loading Data Dictionaries...")
try:
    DATASET_DIR = str(GDSC_DATA_DIR)
    CoExp_dict = joblib.load(os.path.join(DATASET_DIR, 'GeneCoExp_dict.pkl'))
    GRAPH_dict = joblib.load(os.path.join(DATASET_DIR, 'GRAPH_dict.pkl'))
    RMA_dict = joblib.load(os.path.join(DATASET_DIR, 'RMA_dict.pkl'))
    MolGNet_dict = joblib.load(os.path.join(DATASET_DIR, 'MolGNet_dict.pkl'))
except FileNotFoundError:
    print("❌ Error: Dataset files not found. Please check paths.")
    exit()

if len(RMA_dict) > 0:
    sample_key = list(RMA_dict.keys())[0]
    GENE_DIM = len(RMA_dict[sample_key])
    print(f"[*] Detected Gene Dimension: {GENE_DIM}")
else:
    print("❌ Error: RMA_dict is empty!")
    exit()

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


def get_gap_str(current, target):
    diff = current - target
    return f"+{diff:.4f}" if diff > 0 else f"{diff:.4f}"


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 4. RegGAN 五折主程序
# ==========================================
final_results = []

print("\n" + "=" * 80)
print(f"|  STARTING 5-FOLD RegGAN (Dim=768 Fixed)")
print(f"|  Run ID: {RUN_ID} | Folds: {[ARGS.fold] if ARGS.fold is not None else list(range(5))} | Epochs: {EPOCHS}")
print(f"|  Baseline directory: {BASELINE_DIR}")
print(f"|  Result directory: {RESULT_DIR}")
print("=" * 80)

folds_to_run = [ARGS.fold] if ARGS.fold is not None else range(5)
for fold in folds_to_run:
    print(f"\n>>> [Fold {fold}/4] RegGAN Fine-tuning...")

    pretrained_model_path = os.path.join(BASELINE_DIR, f'Best_Model_Fold{fold}.pkl')
    if not os.path.exists(pretrained_model_path):
        print(f"!!! Error: Pretrained model for Fold {fold} not found. Skipping.")
        continue

    Gtrain, Gval, Gtest = get_data_for_fold(fold)
    my_collate = CollateFn()
    train_loader = DataLoader(MyDataSet(Gtrain), batch_size=BATCH_SIZE, shuffle=True, collate_fn=my_collate)
    val_loader = DataLoader(MyDataSet(Gval), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)
    test_loader = DataLoader(MyDataSet(Gtest), batch_size=BATCH_SIZE, shuffle=False, collate_fn=my_collate)

    setup_seed(SEED)

    # -----------------------------------------------------------
    # 初始化模型
    # -----------------------------------------------------------
    encoder = Encoder(GENE_DIM).to(DEVICE)

    # 【核心修正】GNN 输出必须是 768 维，才能和 Generator 的 Attention 层匹配
    gnn = GNN(in_ch=768, out_ch=768).to(DEVICE)

    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
    discriminator = Discriminator(feature_dim=128).to(DEVICE)

    # Load the compatible GeneCoExp predictor and DAE encoder for warm-starting.
    try:
        checkpoint = load_gene_coexpression_checkpoint(pretrained_model_path)
        if not isinstance(checkpoint, tuple) or len(checkpoint) < 3:
            raise ValueError('Expected a GeneCoExp checkpoint tuple: (epoch, predictor, encoder, outputs).')

        generator.load_state_dict(checkpoint[1].state_dict(), strict=True)
        encoder.load_state_dict(checkpoint[2].state_dict(), strict=True)
        print("    -> Warm-start: Baseline weights loaded.")
    except Exception as e:
        raise RuntimeError(
            f"Failed to load the GeneCoExp warm-start checkpoint for fold {fold}: "
            f"{pretrained_model_path}"
        ) from e

    # -----------------------------------------------------------
    # 优化器配置 (把 GNN 加入优化列表)
    # -----------------------------------------------------------
    optimizer_G = optim.Adam([
        {'params': encoder.parameters(), 'lr': 0.5 * LR_G},
        {'params': gnn.parameters(), 'lr': LR_G},  # <--- 必须加入 GNN
        {'params': generator.parameters()}
    ], lr=LR_G)

    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR_D)
    scheduler_G = torch.optim.lr_scheduler.StepLR(optimizer_G, step_size=30, gamma=0.5)

    criterion_mse = nn.MSELoss()
    criterion_gan = nn.BCEWithLogitsLoss()

    v_real_list = [g.ic50.item() for g in Gval]
    t_real_list = [g.ic50.item() for g in Gtest]

    # Keep two distinct non-adversarial references:
    # 1) the exact GeneCoExp checkpoint evaluated on the original drug features;
    # 2) the historical warm-start reference after the newly initialized residual
    #    GCN.  The latter remains the fixed branch used by the original blended
    #    inference implementation, so adding these diagnostics does not change the
    #    training or inference algorithm.
    generator.eval();
    encoder.eval();
    gnn.eval()
    genecoexp_val_pred = []
    genecoexp_test_pred = []
    warmstart_val_pred = []
    warmstart_test_pred = []
    with torch.no_grad():
        for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(val_loader):
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            GeneFt_enc = encoder(GeneFt)
            pred_genecoexp, _ = generator(pyg_batch.x, pyg_batch, GeneFt_enc, CoExpFt)
            DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
            pred_warmstart, _ = generator(DrugFt, pyg_batch, GeneFt_enc, CoExpFt)
            genecoexp_val_pred.extend(torch.squeeze(pred_genecoexp).cpu().tolist())
            warmstart_val_pred.extend(torch.squeeze(pred_warmstart).cpu().tolist())

        for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(test_loader):
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
            GeneFt_enc = encoder(GeneFt)
            pred_genecoexp, _ = generator(pyg_batch.x, pyg_batch, GeneFt_enc, CoExpFt)
            DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
            pred_warmstart, _ = generator(DrugFt, pyg_batch, GeneFt_enc, CoExpFt)
            genecoexp_test_pred.extend(torch.squeeze(pred_genecoexp).cpu().tolist())
            warmstart_test_pred.extend(torch.squeeze(pred_warmstart).cpu().tolist())

    genecoexp_val_pred = np.array(genecoexp_val_pred)
    genecoexp_test_pred = np.array(genecoexp_test_pred)
    warmstart_val_pred = np.array(warmstart_val_pred)
    warmstart_test_pred = np.array(warmstart_test_pred)

    genecoexp_val_mse, genecoexp_val_pcc, genecoexp_val_r2 = compute_metrics(
        v_real_list, genecoexp_val_pred
    )
    genecoexp_mse, genecoexp_pcc, genecoexp_r2 = compute_metrics(
        t_real_list, genecoexp_test_pred
    )
    warmstart_val_mse, warmstart_val_pcc, warmstart_val_r2 = compute_metrics(
        v_real_list, warmstart_val_pred
    )
    warmstart_mse, warmstart_pcc, warmstart_r2 = compute_metrics(
        t_real_list, warmstart_test_pred
    )
    print(
        f"    -> [GeneCoExp checkpoint] Test PCC: {genecoexp_pcc:.4f} | "
        f"R2: {genecoexp_r2:.4f}"
    )
    print(
        f"    -> [Warm-start reference] Test PCC: {warmstart_pcc:.4f} | "
        f"R2: {warmstart_r2:.4f}"
    )

    best_val_pcc = -1.0
    best_test_metrics = (warmstart_mse, warmstart_pcc, warmstart_r2)
    best_adversarial_val_pcc = -1.0
    best_adversarial_test_metrics = (warmstart_mse, warmstart_pcc, warmstart_r2)
    fold_save_path = os.path.join(RESULT_DIR, f'Best_RegGAN_Fold{fold}.pkl')
    standalone_fold_save_path = os.path.join(
        RESULT_DIR, f'Best_RegGAN_Standalone_Fold{fold}.pkl'
    )

    print("-" * 132)
    print(
        f"{'Ep':^3} | {'LR':^9} | {'Adv Val':^8} | {'Adv Test':^8} | "
        f"{'Blend Val':^9} | {'Blend Test':^10} | {'vs Lit':^9} | "
        f"{'Blend R2':^8} | {'State':^6}"
    )
    print("-" * 132)

    # -----------------------------------------------------------
    # 训练循环
    # -----------------------------------------------------------
    for epoch in range(EPOCHS):
        generator.train();
        encoder.train();
        discriminator.train();
        gnn.train()

        for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(train_loader):
            pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)

            # G 前向传播
            GeneFt_encoded = encoder(GeneFt)
            DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)  # (Nodes, 768)
            fake_ic50, feat = generator(DrugFt, pyg_batch, GeneFt_encoded, CoExpFt)

            real_ic50 = pyg_batch.ic50.unsqueeze(1)

            # D 更新
            optimizer_D.zero_grad()
            real_labels = torch.ones_like(fake_ic50) * 0.9
            fake_labels = torch.zeros_like(fake_ic50) * 0.1
            d_loss = (criterion_gan(discriminator(feat.detach(), real_ic50), real_labels) +
                      criterion_gan(discriminator(feat.detach(), fake_ic50.detach()), fake_labels)) / 2
            d_loss.backward()
            optimizer_D.step()

            # G 更新
            optimizer_G.zero_grad()
            mse_loss = criterion_mse(torch.squeeze(fake_ic50), pyg_batch.ic50)
            adv_loss = criterion_gan(discriminator(feat, fake_ic50), torch.ones_like(fake_ic50))
            total_loss = mse_loss + LAMBDA_ADV * adv_loss
            total_loss.backward()
            optimizer_G.step()

        scheduler_G.step()
        current_lr = scheduler_G.get_last_lr()[0]

        # 验证
        generator.eval();
        encoder.eval();
        gnn.eval()
        v_pred_curr = []
        t_pred_curr = []

        with torch.no_grad():
            for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(val_loader):
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                GeneFt_enc = encoder(GeneFt)
                DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
                pred, _ = generator(DrugFt, pyg_batch, GeneFt_enc, CoExpFt)
                v_pred_curr.extend(torch.squeeze(pred).cpu().tolist())

            for it, (pyg_batch, GeneFt, CoExpFt) in enumerate(test_loader):
                pyg_batch, GeneFt, CoExpFt = pyg_batch.to(DEVICE), GeneFt.to(DEVICE), CoExpFt.to(DEVICE)
                GeneFt_enc = encoder(GeneFt)
                DrugFt = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
                pred, _ = generator(DrugFt, pyg_batch, GeneFt_enc, CoExpFt)
                t_pred_curr.extend(torch.squeeze(pred).cpu().tolist())

        v_pred_curr = np.array(v_pred_curr)
        t_pred_curr = np.array(t_pred_curr)
        v_pred_ensemble = (v_pred_curr + warmstart_val_pred) / 2
        t_pred_ensemble = (t_pred_curr + warmstart_test_pred) / 2

        adv_v_mse, adv_v_pcc, adv_v_r2 = compute_metrics(v_real_list, v_pred_curr)
        adv_t_mse, adv_t_pcc, adv_t_r2 = compute_metrics(t_real_list, t_pred_curr)
        _, v_pcc, _ = compute_metrics(v_real_list, v_pred_ensemble)
        t_mse, t_pcc, t_r2 = compute_metrics(t_real_list, t_pred_ensemble)

        is_best_adversarial = False
        if adv_v_pcc > best_adversarial_val_pcc:
            best_adversarial_val_pcc = adv_v_pcc
            best_adversarial_test_metrics = (adv_t_mse, adv_t_pcc, adv_t_r2)
            is_best_adversarial = True
            joblib.dump(
                (
                    epoch,
                    generator,
                    encoder,
                    gnn,
                    {
                        'real': t_real_list,
                        'pred': t_pred_curr,
                        'adversarial_pred': t_pred_curr,
                        'selection_metric': 'Adversarial_Val_PCC',
                    },
                ),
                standalone_fold_save_path,
            )

        is_best = False
        if v_pcc > best_val_pcc:
            best_val_pcc = v_pcc
            best_test_metrics = (t_mse, t_pcc, t_r2)
            is_best = True
            # 【重要】保存 GNN 权重
            joblib.dump(
                (
                    epoch,
                    generator,
                    encoder,
                    gnn,
                    {
                        # Backward-compatible aliases used by existing analyses.
                        'real': t_real_list,
                        'pred': t_pred_ensemble,
                        # Explicit prediction modes for manuscript auditing.
                        'gene_coexp_pred': genecoexp_test_pred,
                        'warmstart_reference_pred': warmstart_test_pred,
                        'adversarial_pred_at_blended_selection': t_pred_curr,
                        'blended_pred': t_pred_ensemble,
                        'selection_metric': 'Blended_Val_PCC',
                    },
                ),
                fold_save_path,
            )

        if is_best and is_best_adversarial:
            best_mark = "BOTH"
        elif is_best:
            best_mark = "BLEND"
        elif is_best_adversarial:
            best_mark = "ADV"
        else:
            best_mark = ""
        gap_pcc = get_gap_str(t_pcc, LIT_TARGET_PCC)

        if is_best or epoch % 5 == 0 or epoch == EPOCHS - 1:
            print(
                f"{epoch:03d} | {current_lr:.1e} | {adv_v_pcc:.4f}   | "
                f"{adv_t_pcc:.4f}   | {v_pcc:.4f}    | {t_pcc:.4f}     | "
                f"{gap_pcc:>8} | {t_r2:.4f}   | {best_mark:^6}"
            )

    print("-" * 132)

    final_results.append({
        'Fold': fold,
        # Backward-compatible primary fields: these remain blended metrics.
        'Val_PCC': best_val_pcc,
        'Test_PCC': best_test_metrics[1],
        'Test_R2': best_test_metrics[2],
        'Test_RMSE': float(np.sqrt(best_test_metrics[0])),
        'Test_MSE': best_test_metrics[0],
        # Explicitly named modes used by the manuscript tables.
        'GeneCoExp_Val_PCC': genecoexp_val_pcc,
        'GeneCoExp_Test_PCC': genecoexp_pcc,
        'GeneCoExp_Test_R2': genecoexp_r2,
        'GeneCoExp_Test_RMSE': float(np.sqrt(genecoexp_mse)),
        'GeneCoExp_Test_MSE': genecoexp_mse,
        'WarmStart_Val_PCC': warmstart_val_pcc,
        'WarmStart_Test_PCC': warmstart_pcc,
        'WarmStart_Test_R2': warmstart_r2,
        'WarmStart_Test_RMSE': float(np.sqrt(warmstart_mse)),
        'WarmStart_Test_MSE': warmstart_mse,
        'Adversarial_Val_PCC': best_adversarial_val_pcc,
        'Adversarial_Test_PCC': best_adversarial_test_metrics[1],
        'Adversarial_Test_R2': best_adversarial_test_metrics[2],
        'Adversarial_Test_RMSE': float(np.sqrt(best_adversarial_test_metrics[0])),
        'Adversarial_Test_MSE': best_adversarial_test_metrics[0],
        'Blended_Val_PCC': best_val_pcc,
        'Blended_Test_PCC': best_test_metrics[1],
        'Blended_Test_R2': best_test_metrics[2],
        'Blended_Test_RMSE': float(np.sqrt(best_test_metrics[0])),
        'Blended_Test_MSE': best_test_metrics[0],
    })

# ==========================================
# 5. 汇总
# ==========================================
print("\n" + "=" * 60);
print("FINAL RegGAN 5-FOLD SUMMARY (Optimized)");
print("=" * 60)
df_res = pd.DataFrame(final_results)

if df_res.empty:
    raise RuntimeError('No cross-validation fold completed; no summary can be computed.')

if ARGS.fold is not None:
    if len(df_res) != 1 or int(df_res.iloc[0]['Fold']) != ARGS.fold:
        raise RuntimeError(f'Fold {ARGS.fold} did not produce exactly one summary row.')
    fold_summary_path = os.path.join(RESULT_DIR, f'Fold{ARGS.fold}_Summary.csv')
    df_res.to_csv(fold_summary_path, index=False)
    print(df_res)
    print(f"Fold summary written to: {fold_summary_path}")
    raise SystemExit(0)

avg_val = df_res['Val_PCC'].mean()
avg_pcc = df_res['Test_PCC'].mean()
avg_r2 = df_res['Test_R2'].mean()
avg_rmse = df_res['Test_RMSE'].mean()
avg_mse = df_res['Test_MSE'].mean()

avg_row = pd.DataFrame([{
    'Fold': 'Average',
    'Val_PCC': avg_val,
    'Test_PCC': avg_pcc,
    'Test_R2': avg_r2,
    'Test_RMSE': avg_rmse,
    'Test_MSE': avg_mse
}])
df_res = pd.concat([df_res, avg_row], ignore_index=True)

print(df_res)
print("-" * 60)
gap_avg = get_gap_str(avg_pcc, LIT_TARGET_PCC)
print(f"Average Test PCC: {avg_pcc:.4f} (vs Lit: {gap_avg})")
print("=" * 60)

summary_path = os.path.join(RESULT_DIR, '5Fold_RegGAN_Optimized_Summary.csv')
df_res.to_csv(summary_path, index=False)
