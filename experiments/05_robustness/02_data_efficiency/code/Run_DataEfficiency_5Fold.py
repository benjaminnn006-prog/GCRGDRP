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
import random
import sys
import time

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


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = str(GDSC_DATA_DIR)
PRETRAIN_PATH = str(PRETRAIN_PATH)

# Model definitions are packaged beside this entrypoint.
from Model import Predictor  # noqa: E402
from Model_DAE import Encoder  # noqa: E402
from Model_GNN import GNN  # noqa: E402
from Model_RegGAN import Discriminator, Generator  # noqa: E402


class GraphDataset(Dataset):
    def __init__(self, graphs):
        self.graphs = graphs

    def __getitem__(self, idx):
        return self.graphs[idx]

    def __len__(self):
        return len(self.graphs)


class CollateFn:
    def __init__(self, follow_batch=None, exclude_keys=None):
        self.follow_batch = follow_batch
        self.exclude_keys = exclude_keys

    def __call__(self, batch):
        pyg_list = [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, ic50=g.ic50) for g in batch]
        pyg_batch = Batch.from_data_list(pyg_list, self.follow_batch, self.exclude_keys)
        gene_ft = torch.stack([g.GEF for g in batch])
        coexp_ft = torch.stack([g.CoExp_Ft for g in batch])
        return pyg_batch, gene_ft, coexp_ft


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def compute_metrics(real, pred):
    y_true = np.array(real)
    y_pred = np.array(pred)
    mse = mean_squared_error(y_true, y_pred)
    pcc = pearsonr(y_true, y_pred)[0] if len(y_pred) > 1 else 0.0
    r2 = r2_score(y_true, y_pred)
    return mse, pcc, r2


def load_feature_dicts():
    coexp_dict = joblib.load(os.path.join(DATASET_DIR, "GeneCoExp_dict.pkl"))
    graph_dict = joblib.load(os.path.join(DATASET_DIR, "GRAPH_dict.pkl"))
    rma_dict = joblib.load(os.path.join(DATASET_DIR, "RMA_dict.pkl"))
    molgnn_dict = joblib.load(os.path.join(DATASET_DIR, "MolGNet_dict.pkl"))
    return coexp_dict, graph_dict, rma_dict, molgnn_dict


def build_coexp_feature_dict(coexp_dict, rma_dict, top_k=256):
    cells = list(rma_dict.keys())
    gef = torch.tensor([rma_dict[cell] for cell in cells], dtype=torch.float32)
    _, indices = torch.sort(gef, descending=True)
    coexp_feature_dict = {}
    for i, cell in enumerate(cells):
        count = 0
        feature = torch.tensor([0.0] * 512, dtype=torch.float32)
        for j in range(top_k):
            idx = int(indices[i, j])
            if idx in coexp_dict:
                count += 1
                feature += torch.tensor(coexp_dict[idx], dtype=torch.float32)
        if count > 0:
            feature = (feature / count).tolist()
        else:
            feature = feature.tolist()
        coexp_feature_dict[cell] = feature
    return coexp_feature_dict


def get_fold_dataframes(fold_num, ratio, sample_seed):
    df_train, df_val, df_test = load_fold_dataframes(DATASET_DIR, fold_num)
    if ratio < 1.0:
        df_train = df_train.sample(frac=ratio, random_state=sample_seed).reset_index(drop=True)
    # The fine-tuned encoder contains BatchNorm.  Two corrected ratio/fold
    # combinations otherwise end in a one-sample batch; remove one deterministic
    # trailing pair instead of silently dropping an arbitrary shuffled batch.
    if len(df_train) % 64 == 1:
        df_train = df_train.iloc[:-1].reset_index(drop=True)

    return df_train, df_val, df_test


def df_to_graphs(df, graph_dict, rma_dict, molgnn_dict, coexp_feature_dict):
    cells = [str(x) for x in df.iloc[:, 0]]
    drugs = [str(x) for x in df.iloc[:, 1]]
    responses = [float(x) for x in df.iloc[:, -1]]

    graphs = []
    for cell, drug, response in zip(cells, drugs, responses):
        if drug in graph_dict and cell in rma_dict:
            graph = graph_dict[drug]
            item = Data(
                x=molgnn_dict[drug],
                edge_index=graph.edge_index,
                edge_attr=graph.edge_attr,
                GEF=torch.tensor(rma_dict[cell], dtype=torch.float32),
                CoExp_Ft=torch.tensor(coexp_feature_dict[cell], dtype=torch.float32),
                ic50=torch.tensor([response], dtype=torch.float32),
            )
            graphs.append(item)
    return graphs


def make_loaders(train_graphs, val_graphs, test_graphs, batch_size):
    collate_fn = CollateFn()
    # The fine-tuned DAE contains BatchNorm layers, which require at least two
    # samples in each training batch. Validation and test sets retain all pairs.
    train_loader = DataLoader(
        GraphDataset(train_graphs),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        # Match the accepted GeneCoExp training path.  The corrected sampling
        # sizes used below do not leave a one-sample final batch.
        drop_last=False,
    )
    val_loader = DataLoader(GraphDataset(val_graphs), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(GraphDataset(test_graphs), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, val_loader, test_loader


def evaluate_baseline(model, encoder, loader, device):
    model.eval()
    encoder.eval()
    real, pred = [], []
    with torch.no_grad():
        for pyg_batch, gene_ft, coexp_ft in loader:
            pyg_batch = pyg_batch.to(device)
            gene_ft = gene_ft.to(device)
            coexp_ft = coexp_ft.to(device)
            gene_ft = encoder(gene_ft)
            output = model(pyg_batch.x, pyg_batch, gene_ft, coexp_ft)
            real.extend(pyg_batch.ic50.cpu().tolist())
            pred.extend(torch.squeeze(output).cpu().tolist())
    return compute_metrics(real, pred), real, pred


def evaluate_reggan(generator, encoder, gnn, loader, device):
    generator.eval()
    encoder.eval()
    gnn.eval()
    real, pred = [], []
    with torch.no_grad():
        for pyg_batch, gene_ft, coexp_ft in loader:
            pyg_batch = pyg_batch.to(device)
            gene_ft = gene_ft.to(device)
            coexp_ft = coexp_ft.to(device)
            gene_ft = encoder(gene_ft)
            drug_ft = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
            output, _ = generator(drug_ft, pyg_batch, gene_ft, coexp_ft)
            real.extend(pyg_batch.ic50.cpu().tolist())
            pred.extend(torch.squeeze(output).cpu().tolist())
    return real, pred


def train_baseline_for_fold(
    fold_num,
    ratio,
    args,
    ratio_dir,
    graph_dict,
    rma_dict,
    molgnn_dict,
    coexp_feature_dict,
    device,
):
    df_train, df_val, df_test = get_fold_dataframes(fold_num, ratio, args.sample_seed + fold_num)
    train_graphs = df_to_graphs(df_train, graph_dict, rma_dict, molgnn_dict, coexp_feature_dict)
    val_graphs = df_to_graphs(df_val, graph_dict, rma_dict, molgnn_dict, coexp_feature_dict)
    test_graphs = df_to_graphs(df_test, graph_dict, rma_dict, molgnn_dict, coexp_feature_dict)
    train_loader, val_loader, test_loader = make_loaders(train_graphs, val_graphs, test_graphs, args.batch_size)

    # The accepted five-fold baseline deliberately reuses the same seed for
    # every fold; fold membership, rather than seed drift, is the replicate.
    setup_seed(args.seed)
    gene_dim = len(next(iter(rma_dict.values())))
    encoder, _ = joblib.load(PRETRAIN_PATH)
    encoder = encoder.to(device)
    model = Predictor(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(device)
    optimizer = optim.Adam(
        [{"params": encoder.parameters(), "lr": 0.5 * args.lr_baseline}, {"params": model.parameters()}],
        lr=args.lr_baseline,
    )
    loss_func = nn.MSELoss()

    best_val_pcc = -1.0
    best_test_metrics = (0.0, 0.0, 0.0)
    fold_save_path = os.path.join(ratio_dir, f"Best_Baseline_Fold{fold_num}.pkl")

    for _ in range(args.baseline_epochs):
        model.train()
        encoder.train()
        for pyg_batch, gene_ft, coexp_ft in train_loader:
            pyg_batch = pyg_batch.to(device)
            gene_ft = gene_ft.to(device)
            coexp_ft = coexp_ft.to(device)
            gene_ft = encoder(gene_ft)
            pred = model(pyg_batch.x, pyg_batch, gene_ft, coexp_ft)
            loss = loss_func(torch.squeeze(pred), pyg_batch.ic50)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_metrics, _, _ = evaluate_baseline(model, encoder, val_loader, device)
        test_metrics, test_real, test_pred = evaluate_baseline(model, encoder, test_loader, device)
        _, val_pcc, _ = val_metrics

        if val_pcc > best_val_pcc:
            best_val_pcc = val_pcc
            best_test_metrics = test_metrics
            joblib.dump((0, model, encoder, {"real": test_real, "pred": test_pred}), fold_save_path)

    return {
        "fold": fold_num,
        "ratio": ratio,
        "train_size": len(train_graphs),
        "baseline_checkpoint": fold_save_path,
        "baseline_test_pcc": best_test_metrics[1],
        "baseline_test_r2": best_test_metrics[2],
        "baseline_test_rmse": float(np.sqrt(best_test_metrics[0])),
        "baseline_test_mse": best_test_metrics[0],
    }


def train_reggan_for_fold(
    fold_num,
    ratio,
    args,
    ratio_dir,
    baseline_checkpoint,
    graph_dict,
    rma_dict,
    molgnn_dict,
    coexp_feature_dict,
    device,
):
    df_train, df_val, df_test = get_fold_dataframes(fold_num, ratio, args.sample_seed + fold_num)
    train_graphs = df_to_graphs(df_train, graph_dict, rma_dict, molgnn_dict, coexp_feature_dict)
    val_graphs = df_to_graphs(df_val, graph_dict, rma_dict, molgnn_dict, coexp_feature_dict)
    test_graphs = df_to_graphs(df_test, graph_dict, rma_dict, molgnn_dict, coexp_feature_dict)
    train_loader, val_loader, test_loader = make_loaders(train_graphs, val_graphs, test_graphs, args.batch_size)

    # Reproduce the initialization order and seed of the accepted main model.
    setup_seed(args.seed)
    gene_dim = len(next(iter(rma_dict.values())))

    encoder = Encoder(gene_dim).to(device)
    gnn = GNN(in_ch=768, out_ch=768).to(device)
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(device)
    discriminator = Discriminator(feature_dim=128).to(device)

    checkpoint = joblib.load(baseline_checkpoint)
    generator.load_state_dict(checkpoint[1].state_dict(), strict=True)
    encoder.load_state_dict(checkpoint[2].state_dict(), strict=True)

    optimizer_g = optim.Adam(
        [
            {"params": encoder.parameters(), "lr": 0.5 * args.lr_reggan},
            {"params": gnn.parameters(), "lr": args.lr_reggan},
            {"params": generator.parameters()},
        ],
        lr=args.lr_reggan,
    )
    optimizer_d = optim.Adam(discriminator.parameters(), lr=args.lr_discriminator)
    scheduler_g = torch.optim.lr_scheduler.StepLR(optimizer_g, step_size=30, gamma=0.5)
    criterion_mse = nn.MSELoss()
    criterion_gan = nn.BCEWithLogitsLoss()

    v_real_list = [g.ic50.item() for g in val_graphs]
    t_real_list = [g.ic50.item() for g in test_graphs]

    baseline_val_real, baseline_val_pred = evaluate_reggan(generator, encoder, gnn, val_loader, device)
    baseline_test_real, baseline_test_pred = evaluate_reggan(generator, encoder, gnn, test_loader, device)
    assert len(baseline_val_real) == len(v_real_list)
    assert len(baseline_test_real) == len(t_real_list)

    baseline_val_pred = np.array(baseline_val_pred)
    baseline_test_pred = np.array(baseline_test_pred)

    best_val_pcc = -1.0
    best_test_metrics = (mean_squared_error(t_real_list, baseline_test_pred), pearsonr(t_real_list, baseline_test_pred)[0], r2_score(t_real_list, baseline_test_pred))
    fold_save_path = os.path.join(ratio_dir, f"Best_RegGAN_Fold{fold_num}.pkl")

    for _ in range(args.reggan_epochs):
        generator.train()
        encoder.train()
        discriminator.train()
        gnn.train()

        for pyg_batch, gene_ft, coexp_ft in train_loader:
            pyg_batch = pyg_batch.to(device)
            gene_ft = gene_ft.to(device)
            coexp_ft = coexp_ft.to(device)

            gene_ft_encoded = encoder(gene_ft)
            drug_ft = gnn(pyg_batch.x, pyg_batch.edge_index, pyg_batch.batch)
            fake_ic50, feat = generator(drug_ft, pyg_batch, gene_ft_encoded, coexp_ft)
            real_ic50 = pyg_batch.ic50.unsqueeze(1)

            optimizer_d.zero_grad()
            real_labels = torch.ones_like(fake_ic50) * 0.9
            fake_labels = torch.zeros_like(fake_ic50) * 0.1
            d_loss = (
                criterion_gan(discriminator(feat.detach(), real_ic50), real_labels)
                + criterion_gan(discriminator(feat.detach(), fake_ic50.detach()), fake_labels)
            ) / 2
            d_loss.backward()
            optimizer_d.step()

            optimizer_g.zero_grad()
            mse_loss = criterion_mse(torch.squeeze(fake_ic50), pyg_batch.ic50)
            adv_loss = criterion_gan(discriminator(feat, fake_ic50), torch.ones_like(fake_ic50))
            total_loss = mse_loss + args.lambda_adv * adv_loss
            total_loss.backward()
            optimizer_g.step()

        scheduler_g.step()

        _, val_pred_curr = evaluate_reggan(generator, encoder, gnn, val_loader, device)
        _, test_pred_curr = evaluate_reggan(generator, encoder, gnn, test_loader, device)
        val_pred_ensemble = (np.array(val_pred_curr) + baseline_val_pred) / 2
        test_pred_ensemble = (np.array(test_pred_curr) + baseline_test_pred) / 2

        _, val_pcc, _ = compute_metrics(v_real_list, val_pred_ensemble)
        test_metrics = compute_metrics(t_real_list, test_pred_ensemble)

        if val_pcc > best_val_pcc:
            best_val_pcc = val_pcc
            best_test_metrics = test_metrics
            joblib.dump(
                (0, generator, encoder, gnn, {"real": t_real_list, "pred": test_pred_ensemble.tolist()}),
                fold_save_path,
            )

    return {
        "fold": fold_num,
        "ratio": ratio,
        "reggan_test_pcc": best_test_metrics[1],
        "reggan_test_r2": best_test_metrics[2],
        "reggan_test_rmse": float(np.sqrt(best_test_metrics[0])),
        "reggan_test_mse": best_test_metrics[0],
        "reggan_checkpoint": fold_save_path,
    }


def summarize_ratio(results_df):
    summary_rows = []
    for ratio, sub_df in results_df.groupby("ratio"):
        summary_rows.append(
            {
                "Ratio": ratio,
                "TrainSizeMean": sub_df["train_size"].mean(),
                "Baseline_PCC_Mean": sub_df["baseline_test_pcc"].mean(),
                "Baseline_PCC_Std": sub_df["baseline_test_pcc"].std(ddof=1),
                "RegGAN_PCC_Mean": sub_df["reggan_test_pcc"].mean(),
                "RegGAN_PCC_Std": sub_df["reggan_test_pcc"].std(ddof=1),
                "RegGAN_R2_Mean": sub_df["reggan_test_r2"].mean(),
                "RegGAN_R2_Std": sub_df["reggan_test_r2"].std(ddof=1),
            }
        )
    return pd.DataFrame(summary_rows).sort_values("Ratio").reset_index(drop=True)


def parse_args():
    parser = argparse.ArgumentParser(description="5-fold data-efficiency rerun aligned with the final optimized pipeline.")
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--baseline-epochs", type=int, default=100)
    parser.add_argument("--reggan-epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-baseline", type=float, default=1e-5)
    parser.add_argument("--lr-reggan", type=float, default=1e-5)
    parser.add_argument("--lr-discriminator", type=float, default=1e-6)
    parser.add_argument("--lambda-adv", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=14946934)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--task-only",
        action="store_true",
        help="Run exactly one ratio/fold and write only its concurrency-safe fold summary.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not all(ch.isalnum() or ch in "._-" for ch in args.run_id):
        raise ValueError(f"Invalid run ID: {args.run_id}")
    if args.task_only and (len(args.ratios) != 1 or len(args.folds) != 1):
        raise ValueError("--task-only requires exactly one --ratios value and one --folds value")
    result_dir = str(
        experiment_results_dir(__file__) / f"Run_DataEfficiency_Corrected_{args.run_id}"
    )
    os.makedirs(result_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print("Running 5-fold data-efficiency experiment aligned with the final optimized workflow")
    print(f"Device: {device}")
    print(f"Ratios: {args.ratios}")
    print(f"Folds: {args.folds}")
    print("=" * 80)

    coexp_dict, graph_dict, rma_dict, molgnn_dict = load_feature_dicts()
    coexp_feature_dict = build_coexp_feature_dict(coexp_dict, rma_dict)

    all_rows = []
    global_start = time.time()

    for ratio in args.ratios:
        ratio_tag = f"ratio_{int(round(ratio * 100)):03d}"
        ratio_dir = os.path.join(result_dir, ratio_tag)
        os.makedirs(ratio_dir, exist_ok=True)
        print(f"\n{'-' * 80}\nProcessing ratio {ratio:.1%}\n{'-' * 80}")

        for fold_num in args.folds:
            print(f"[Baseline] Ratio {ratio:.1%} | Fold {fold_num}")
            baseline_info = train_baseline_for_fold(
                fold_num,
                ratio,
                args,
                ratio_dir,
                graph_dict,
                rma_dict,
                molgnn_dict,
                coexp_feature_dict,
                device,
            )

            print(f"[RegGAN]   Ratio {ratio:.1%} | Fold {fold_num}")
            reggan_info = train_reggan_for_fold(
                fold_num,
                ratio,
                args,
                ratio_dir,
                baseline_info["baseline_checkpoint"],
                graph_dict,
                rma_dict,
                molgnn_dict,
                coexp_feature_dict,
                device,
            )

            row = {**baseline_info, **reggan_info}
            all_rows.append(row)
            pd.DataFrame([row]).to_csv(
                os.path.join(ratio_dir, f"Fold{fold_num}_Summary.csv"), index=False
            )
            print(
                f"    -> Fold {fold_num} done | Baseline PCC: {row['baseline_test_pcc']:.4f} | "
                f"Optimized PCC: {row['reggan_test_pcc']:.4f}"
            )

    all_results_df = pd.DataFrame(all_rows)
    if args.task_only:
        print("Concurrency-safe data-efficiency task completed.")
        print(all_results_df.to_string(index=False))
        return
    all_results_path = os.path.join(result_dir, "DataEfficiency_5Fold_AllRuns.csv")
    all_results_df.to_csv(all_results_path, index=False)

    summary_df = summarize_ratio(all_results_df)
    summary_path = os.path.join(result_dir, "DataEfficiency_5Fold_Summary.csv")
    summary_df.to_csv(summary_path, index=False)

    root_summary_path = os.path.join(BASE_DIR, "DataEfficiency_5Fold_Summary.csv")
    summary_df.to_csv(root_summary_path, index=False)

    duration_min = (time.time() - global_start) / 60.0
    print("\n" + "=" * 80)
    print("Data-efficiency rerun completed.")
    print(f"Result directory: {result_dir}")
    print(f"All runs CSV: {all_results_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"Root summary copy: {root_summary_path}")
    print(f"Elapsed time: {duration_min:.1f} min")
    print("=" * 80)
    print(summary_df)


if __name__ == "__main__":
    main()
