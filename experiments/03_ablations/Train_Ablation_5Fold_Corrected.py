#!/usr/bin/env python3
"""Fair, corrected-split GCMG-DRP ablation training.

Every mode follows the accepted main-model protocol (warm start, optimizer,
scheduler, split loader, epoch count, and validation-only model selection).
Only the named component is changed.  Both standalone and historical blended
inference are recorded so the manuscript comparison can use like-for-like
inference modes.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import math
import os
import re
import sys
from abc import ABC
from pathlib import Path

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
from torch_geometric.nn import GCNConv


PROJECT_ROOT = next(
    path for path in Path(__file__).resolve().parents if (path / "PROJECT_ROOT").exists()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MAIN_CODE_DIR = PROJECT_ROOT / "experiments" / "01_main" / "02_gcmg_drp" / "code"
BASELINE_CODE_DIR = (
    PROJECT_ROOT / "experiments" / "01_main" / "01_gene_coexpression_baseline" / "code"
)
if str(MAIN_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_CODE_DIR))

from shared.project_paths import GDSC_DATA_DIR  # noqa: E402
from shared.splits import load_fold_dataframes  # noqa: E402
from Model_DAE import Encoder  # noqa: E402
from Model_GNN import GNN as ResidualGNN  # noqa: E402
from Model_RegGAN import Discriminator, Generator, setup_seed  # noqa: E402


MODE_CONFIG = {
    "no_gene": {
        "label": "NoGene",
        "experiment": "01_no_gene",
        "description": "zero gene-expression and co-expression inputs",
    },
    "no_coexp": {
        "label": "NoCoExp",
        "experiment": "02_no_coexpression",
        "description": "zero co-expression input only",
    },
    "no_gan": {
        "label": "NoGAN",
        "experiment": "03_no_adversarial",
        "description": "remove discriminator and adversarial loss only",
    },
    "no_res": {
        "label": "NoRes",
        "experiment": "04_no_residual_gcn",
        "description": "replace residual GCN with a standard GCN",
    },
}

BATCH_SIZE = 64
LR_G = 1e-5
LR_D = 1e-6
LAMBDA_ADV = 0.005
SEED = 14946934


def normalized_run_id(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not token:
        raise ValueError("run ID must contain at least one letter or number")
    return token


def load_gene_coexpression_checkpoint(path: Path):
    """Load the accepted baseline checkpoint without hiding incompatibilities."""
    if not BASELINE_CODE_DIR.is_dir():
        raise FileNotFoundError(f"Baseline code directory not found: {BASELINE_CODE_DIR}")
    baseline_code = str(BASELINE_CODE_DIR)
    if baseline_code not in sys.path:
        sys.path.insert(0, baseline_code)
    importlib.import_module("Model")
    checkpoint = joblib.load(path)
    if not isinstance(checkpoint, tuple) or len(checkpoint) < 3:
        raise ValueError(
            f"Expected (epoch, predictor, encoder, outputs) checkpoint: {path}"
        )
    return checkpoint


class StandardGCN(nn.Module):
    """One-layer standard GCN matching the main block except for its residual path."""

    def __init__(self, in_ch: int = 768, out_ch: int = 768):
        super().__init__()
        self.conv1 = GCNConv(in_ch, out_ch)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x, edge_index, batch=None):
        del batch
        out = self.conv1(x, edge_index)
        out = self.relu(out)
        out = self.dropout(out)
        return self.norm(out)


class GraphDataset(Dataset, ABC):
    def __init__(self, graphs):
        self.graphs = graphs

    def __getitem__(self, index):
        return self.graphs[index]

    def __len__(self):
        return len(self.graphs)


class CollateFn:
    def __call__(self, samples):
        pyg_list = [
            Data(
                x=sample.x,
                edge_index=sample.edge_index,
                edge_attr=sample.edge_attr,
                ic50=sample.ic50,
            )
            for sample in samples
        ]
        pyg_batch = Batch.from_data_list(pyg_list)
        gene_features = torch.stack([sample.GEF for sample in samples])
        coexp_features = torch.stack([sample.CoExp_Ft for sample in samples])
        return pyg_batch, gene_features, coexp_features


def compute_metrics(real, pred):
    y_true = np.asarray(real, dtype=float).reshape(-1)
    y_pred = np.asarray(pred, dtype=float).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Prediction shape mismatch: {y_true.shape} != {y_pred.shape}")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Non-finite target or prediction detected")
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(math.sqrt(mse))
    pcc = float(pearsonr(y_true, y_pred)[0]) if len(y_pred) > 1 else float("nan")
    r2 = float(r2_score(y_true, y_pred))
    return {"PCC": pcc, "R2": r2, "RMSE": rmse, "MSE": mse}


def evaluate(generator, encoder, gnn, loader, device):
    generator.eval()
    encoder.eval()
    gnn.eval()
    predictions = []
    with torch.no_grad():
        for pyg_batch, gene_features, coexp_features in loader:
            pyg_batch = pyg_batch.to(device)
            gene_features = gene_features.to(device)
            coexp_features = coexp_features.to(device)
            encoded_gene = encoder(gene_features)
            drug_features = gnn(
                pyg_batch.x, pyg_batch.edge_index, getattr(pyg_batch, "batch", None)
            )
            pred, _ = generator(
                drug_features, pyg_batch, encoded_gene, coexp_features
            )
            predictions.extend(pred.reshape(-1).cpu().tolist())
    return np.asarray(predictions, dtype=float)


def checkpoint_payload(
    epoch,
    generator,
    encoder,
    gnn,
    real,
    pred,
    mode,
    inference_mode,
    selection_metric,
):
    return (
        epoch,
        generator,
        encoder,
        gnn,
        {
            "real": np.asarray(real, dtype=float),
            "pred": np.asarray(pred, dtype=float),
            "ablation_mode": mode,
            "inference_mode": inference_mode,
            "selection_metric": selection_metric,
        },
    )


def main():
    parser = argparse.ArgumentParser(description="Corrected GCMG-DRP ablations")
    parser.add_argument("--mode", required=True, choices=MODE_CONFIG)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--baseline-dir", required=True)
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be positive")

    mode = args.mode
    fold = args.fold
    config = MODE_CONFIG[mode]
    run_id = normalized_run_id(args.run_id)
    baseline_dir = Path(args.baseline_dir).resolve()
    baseline_checkpoint = baseline_dir / f"Best_Model_Fold{fold}.pkl"
    if not baseline_checkpoint.is_file():
        raise FileNotFoundError(f"Missing baseline checkpoint: {baseline_checkpoint}")

    result_dir = (
        PROJECT_ROOT
        / "experiments"
        / "03_ablations"
        / config["experiment"]
        / "results"
        / f"Run_{config['label']}_Corrected_{run_id}"
    )
    result_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("CORRECTED GCMG-DRP ABLATION")
    print(f"Mode: {mode} ({config['description']})")
    print(f"Fold: {fold} | Epochs: {args.epochs} | Run ID: {run_id}")
    print(f"Baseline: {baseline_checkpoint}")
    print(f"Result directory: {result_dir}")
    print("=" * 96)

    data_dir = Path(GDSC_DATA_DIR)
    coexp_dict = joblib.load(data_dir / "GeneCoExp_dict.pkl")
    graph_dict = joblib.load(data_dir / "GRAPH_dict.pkl")
    rma_dict = joblib.load(data_dir / "RMA_dict.pkl")
    molgnet_dict = joblib.load(data_dir / "MolGNet_dict.pkl")

    if not rma_dict:
        raise ValueError("RMA dictionary is empty")
    gene_dim = len(next(iter(rma_dict.values())))

    cells = list(rma_dict)
    expression_matrix = torch.tensor(
        [rma_dict[cell] for cell in cells], dtype=torch.float32
    )
    top_gene_indices = torch.argsort(expression_matrix, dim=1, descending=True)
    coexp_features = {}
    for cell_index, cell in enumerate(cells):
        vectors = [
            torch.tensor(coexp_dict[index], dtype=torch.float32)
            for index in top_gene_indices[cell_index, :256].tolist()
            if index in coexp_dict
        ]
        if vectors:
            coexp_features[cell] = torch.stack(vectors).mean(dim=0)
        else:
            coexp_features[cell] = torch.zeros(512, dtype=torch.float32)

    def dataframe_to_graphs(frame):
        graphs = []
        for row in frame.itertuples(index=False, name=None):
            cell = str(row[0])
            drug = str(row[1])
            target = float(row[-1])
            if drug not in graph_dict or drug not in molgnet_dict or cell not in rma_dict:
                continue

            gene = torch.tensor(rma_dict[cell], dtype=torch.float32)
            coexp = coexp_features[cell].clone()
            if mode == "no_gene":
                gene = torch.zeros_like(gene)
                coexp = torch.zeros_like(coexp)
            elif mode == "no_coexp":
                coexp = torch.zeros_like(coexp)

            source_graph = graph_dict[drug]
            graphs.append(
                Data(
                    x=molgnet_dict[drug],
                    edge_index=source_graph.edge_index,
                    edge_attr=source_graph.edge_attr,
                    GEF=gene,
                    CoExp_Ft=coexp,
                    ic50=torch.tensor([target], dtype=torch.float32),
                )
            )
        if len(graphs) != len(frame):
            raise ValueError(
                f"Feature lookup dropped rows: expected {len(frame)}, built {len(graphs)}"
            )
        return graphs

    train_frame, val_frame, test_frame = load_fold_dataframes(data_dir, fold)
    train_graphs = dataframe_to_graphs(train_frame)
    val_graphs = dataframe_to_graphs(val_frame)
    test_graphs = dataframe_to_graphs(test_frame)
    print(
        f"Pairs: train={len(train_graphs)} val={len(val_graphs)} test={len(test_graphs)}"
    )

    setup_seed(SEED)
    collate = CollateFn()
    train_loader = DataLoader(
        GraphDataset(train_graphs),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        GraphDataset(val_graphs),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        GraphDataset(test_graphs),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("A CUDA GPU is required for the formal ablation run")

    encoder = Encoder(gene_dim).to(device)
    gnn = (
        StandardGCN(in_ch=768, out_ch=768)
        if mode == "no_res"
        else ResidualGNN(in_ch=768, out_ch=768)
    ).to(device)
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(device)
    discriminator = None if mode == "no_gan" else Discriminator(feature_dim=128).to(device)

    checkpoint = load_gene_coexpression_checkpoint(baseline_checkpoint)
    generator.load_state_dict(checkpoint[1].state_dict(), strict=True)
    encoder.load_state_dict(checkpoint[2].state_dict(), strict=True)
    print("Warm-start checkpoint compatibility passed.")

    optimizer_g = optim.Adam(
        [
            {"params": encoder.parameters(), "lr": 0.5 * LR_G},
            {"params": gnn.parameters(), "lr": LR_G},
            {"params": generator.parameters()},
        ],
        lr=LR_G,
    )
    optimizer_d = (
        None if discriminator is None else optim.Adam(discriminator.parameters(), lr=LR_D)
    )
    scheduler_g = torch.optim.lr_scheduler.StepLR(
        optimizer_g, step_size=30, gamma=0.5
    )
    criterion_mse = nn.MSELoss()
    criterion_gan = nn.BCEWithLogitsLoss()

    val_real = np.asarray([graph.ic50.item() for graph in val_graphs], dtype=float)
    test_real = np.asarray([graph.ic50.item() for graph in test_graphs], dtype=float)

    fixed_val_pred = evaluate(generator, encoder, gnn, val_loader, device)
    fixed_test_pred = evaluate(generator, encoder, gnn, test_loader, device)
    fixed_test_metrics = compute_metrics(test_real, fixed_test_pred)
    print(
        "Fixed ablated warm-start: "
        f"PCC={fixed_test_metrics['PCC']:.6f} R2={fixed_test_metrics['R2']:.6f}"
    )

    best_standalone_val = -float("inf")
    best_blended_val = -float("inf")
    best_standalone = None
    best_blended = None
    standalone_path = result_dir / f"Best_{config['label']}_Standalone_Fold{fold}.pkl"
    blended_path = result_dir / f"Best_{config['label']}_Blended_Fold{fold}.pkl"

    for epoch in range(args.epochs):
        generator.train()
        encoder.train()
        gnn.train()
        if discriminator is not None:
            discriminator.train()

        for pyg_batch, gene_features, coexp in train_loader:
            pyg_batch = pyg_batch.to(device)
            gene_features = gene_features.to(device)
            coexp = coexp.to(device)
            encoded_gene = encoder(gene_features)
            drug_features = gnn(
                pyg_batch.x, pyg_batch.edge_index, getattr(pyg_batch, "batch", None)
            )
            pred, latent = generator(
                drug_features, pyg_batch, encoded_gene, coexp
            )

            if discriminator is not None:
                optimizer_d.zero_grad()
                real_target = pyg_batch.ic50.reshape(-1, 1)
                real_labels = torch.ones_like(pred) * 0.9
                fake_labels = torch.zeros_like(pred)
                d_loss = (
                    criterion_gan(discriminator(latent.detach(), real_target), real_labels)
                    + criterion_gan(
                        discriminator(latent.detach(), pred.detach()), fake_labels
                    )
                ) / 2
                d_loss.backward()
                optimizer_d.step()

            optimizer_g.zero_grad()
            mse_loss = criterion_mse(pred.reshape(-1), pyg_batch.ic50.reshape(-1))
            if discriminator is None:
                total_loss = mse_loss
            else:
                adv_loss = criterion_gan(
                    discriminator(latent, pred), torch.ones_like(pred)
                )
                total_loss = mse_loss + LAMBDA_ADV * adv_loss
            total_loss.backward()
            optimizer_g.step()

        scheduler_g.step()
        standalone_val_pred = evaluate(generator, encoder, gnn, val_loader, device)
        standalone_test_pred = evaluate(generator, encoder, gnn, test_loader, device)
        blended_val_pred = (standalone_val_pred + fixed_val_pred) / 2
        blended_test_pred = (standalone_test_pred + fixed_test_pred) / 2

        standalone_val_metrics = compute_metrics(val_real, standalone_val_pred)
        standalone_test_metrics = compute_metrics(test_real, standalone_test_pred)
        blended_val_metrics = compute_metrics(val_real, blended_val_pred)
        blended_test_metrics = compute_metrics(test_real, blended_test_pred)

        marks = []
        if standalone_val_metrics["PCC"] > best_standalone_val:
            best_standalone_val = standalone_val_metrics["PCC"]
            best_standalone = {
                "epoch": epoch,
                "val": standalone_val_metrics,
                "test": standalone_test_metrics,
            }
            joblib.dump(
                checkpoint_payload(
                    epoch,
                    generator,
                    encoder,
                    gnn,
                    test_real,
                    standalone_test_pred,
                    mode,
                    "standalone",
                    "Standalone_Val_PCC",
                ),
                standalone_path,
            )
            marks.append("STANDALONE")

        if blended_val_metrics["PCC"] > best_blended_val:
            best_blended_val = blended_val_metrics["PCC"]
            best_blended = {
                "epoch": epoch,
                "val": blended_val_metrics,
                "test": blended_test_metrics,
            }
            joblib.dump(
                checkpoint_payload(
                    epoch,
                    generator,
                    encoder,
                    gnn,
                    test_real,
                    blended_test_pred,
                    mode,
                    "blended",
                    "Blended_Val_PCC",
                ),
                blended_path,
            )
            marks.append("BLENDED")

        if marks or epoch % 5 == 0 or epoch == args.epochs - 1:
            print(
                f"Epoch {epoch:03d} | standalone val/test "
                f"{standalone_val_metrics['PCC']:.4f}/{standalone_test_metrics['PCC']:.4f} "
                f"R2={standalone_test_metrics['R2']:.4f} | blended val/test "
                f"{blended_val_metrics['PCC']:.4f}/{blended_test_metrics['PCC']:.4f} "
                f"R2={blended_test_metrics['R2']:.4f} | {'+'.join(marks)}"
            )

    if best_standalone is None or best_blended is None:
        raise RuntimeError("No valid checkpoint was selected")

    row = {
        "Fold": fold,
        "Mode": mode,
        "Description": config["description"],
        "Epochs_Configured": args.epochs,
        "FixedWarmStart_Test_PCC": fixed_test_metrics["PCC"],
        "FixedWarmStart_Test_R2": fixed_test_metrics["R2"],
        "FixedWarmStart_Test_RMSE": fixed_test_metrics["RMSE"],
        "FixedWarmStart_Test_MSE": fixed_test_metrics["MSE"],
        "Standalone_Best_Epoch": best_standalone["epoch"],
        "Standalone_Val_PCC": best_standalone["val"]["PCC"],
        "Standalone_Test_PCC": best_standalone["test"]["PCC"],
        "Standalone_Test_R2": best_standalone["test"]["R2"],
        "Standalone_Test_RMSE": best_standalone["test"]["RMSE"],
        "Standalone_Test_MSE": best_standalone["test"]["MSE"],
        "Blended_Best_Epoch": best_blended["epoch"],
        "Blended_Val_PCC": best_blended["val"]["PCC"],
        "Blended_Test_PCC": best_blended["test"]["PCC"],
        "Blended_Test_R2": best_blended["test"]["R2"],
        "Blended_Test_RMSE": best_blended["test"]["RMSE"],
        "Blended_Test_MSE": best_blended["test"]["MSE"],
    }
    summary_path = result_dir / f"Fold{fold}_Summary.csv"
    pd.DataFrame([row]).to_csv(summary_path, index=False)
    print("=" * 96)
    print(pd.DataFrame([row]).to_string(index=False))
    print(f"Fold summary written to: {summary_path}")


if __name__ == "__main__":
    main()
