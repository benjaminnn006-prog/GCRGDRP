#!/usr/bin/env python3
"""Publication-grade, paired comparison of GCMG-DRP fusion strategies.

All six strategies are trained through this one entry point with the same
corrected fold, seed, optimizer, schedule, loss and validation-only selection.
Only the expression/drug/co-expression fusion operator changes.  To avoid
giving dual-query attention an initialization advantage, every strategy loads
the same encoder and the same compatible dense predictor layers; all fusion
operator parameters are freshly initialized from the paired seed.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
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
from Model_RegGAN import (  # noqa: E402
    Discriminator as MainDiscriminator,
    Generator as MainGenerator,
    setup_seed,
)


VARIANTS = {
    "dual_query": {
        "group": "fusion",
        "label": "DualQueryAttention",
    },
    "concat": {
        "group": "fusion",
        "label": "Concatenation",
        "model": "experiments/04_fusion/01_concatenation/code/Model_RegGAN_Concat.py",
    },
    "addition": {
        "group": "fusion",
        "label": "Addition",
        "model": "experiments/04_fusion/02_addition/code/Model_RegGAN_Add.py",
    },
    "gated": {
        "group": "fusion",
        "label": "GatedFusion",
        "model": "experiments/04_fusion/03_gated/code/Model_RegGAN_Gated.py",
    },
    "query_expr": {
        "group": "fusion",
        "label": "ExpressionOnlyQuery",
        "model": "experiments/04_fusion/04_single_query/code/Model_RegGAN_SingleQuery.py",
        "query_mode": "expr",
    },
    "query_coexp": {
        "group": "fusion",
        "label": "CoexpressionOnlyQuery",
        "model": "experiments/04_fusion/04_single_query/code/Model_RegGAN_SingleQuery.py",
        "query_mode": "coexp",
    },
}

BATCH_SIZE = 64
LR_G = 1e-5
LR_D = 1e-6
LAMBDA_ADV = 0.005


def normalized_run_id(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not token:
        raise ValueError("run ID must contain at least one letter or number")
    return token


def load_module_from_path(name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing variant model: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Python module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_gene_coexpression_checkpoint(path: Path):
    if not BASELINE_CODE_DIR.is_dir():
        raise FileNotFoundError(f"Missing baseline code: {BASELINE_CODE_DIR}")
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
    """Residual-free counterpart used only for the NoRes stability check."""

    def __init__(self, in_ch: int = 768, out_ch: int = 768):
        super().__init__()
        self.conv1 = GCNConv(in_ch, out_ch)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x, edge_index, batch=None):
        del batch
        return self.norm(self.dropout(self.relu(self.conv1(x, edge_index))))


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
        raise ValueError("Non-finite targets or predictions detected")
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "PCC": float(pearsonr(y_true, y_pred)[0]),
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(math.sqrt(mse)),
        "MSE": mse,
    }


def unpack_generator_output(output):
    if not isinstance(output, (tuple, list)) or len(output) < 2:
        raise TypeError("Generator must return at least (prediction, latent_feature)")
    return output[0], output[1]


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
            pred, _ = unpack_generator_output(
                generator(drug_features, pyg_batch, encoded_gene, coexp_features)
            )
            predictions.extend(pred.reshape(-1).cpu().tolist())
    return np.asarray(predictions, dtype=float)


def create_models(variant, gene_dim, device):
    config = VARIANTS[variant]
    if variant == "dual_query":
        generator = MainGenerator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3)
        discriminator_cls = MainDiscriminator
    else:
        model_path = PROJECT_ROOT / config["model"]
        module = load_module_from_path(f"phase5_{variant}_model", model_path)
        kwargs = {}
        if "query_mode" in config:
            kwargs["query_mode"] = config["query_mode"]
        generator = module.Generator(
            None, None, 3, [256, 128, 1, 1, 1, 1], 0.3, **kwargs
        )
        discriminator_cls = module.Discriminator

    encoder = Encoder(gene_dim)
    gnn = ResidualGNN(768, 768)
    discriminator = discriminator_cls(feature_dim=128)
    return (
        generator.to(device),
        encoder.to(device),
        gnn.to(device),
        None if discriminator is None else discriminator.to(device),
    )


def audited_warm_start(generator, encoder, checkpoint):
    encoder.load_state_dict(checkpoint[2].state_dict(), strict=True)
    source = checkpoint[1].state_dict()
    target = generator.state_dict()
    compatible = {
        key: value
        for key, value in source.items()
        if key.startswith("dense_layers.")
        and key in target
        and tuple(value.shape) == tuple(target[key].shape)
    }
    required_dense = [key for key in target if key.startswith("dense_layers.")]
    missing_dense = [key for key in required_dense if key not in compatible]
    if missing_dense:
        raise RuntimeError(
            "Fusion warm-start is missing compatible predictor layers: "
            + ", ".join(missing_dense[:8])
        )
    incompatible = generator.load_state_dict(compatible, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    if unexpected:
        raise RuntimeError(f"Unexpected warm-start keys: {unexpected}")
    loaded_non_dense = [key for key in compatible if not key.startswith("dense_layers.")]
    if loaded_non_dense:
        raise RuntimeError(f"Fusion parameters leaked into warm start: {loaded_non_dense}")
    return len(compatible), len(incompatible.missing_keys), "common_dense_only"


def main():
    parser = argparse.ArgumentParser(description="Publication fusion comparison v8")
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--save-checkpoint", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    config = VARIANTS[args.variant]
    run_id = normalized_run_id(args.run_id)
    baseline_dir = Path(args.baseline_dir).resolve()
    checkpoint_path = baseline_dir / f"Best_Model_Fold{args.fold}.pkl"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing baseline checkpoint: {checkpoint_path}")

    result_dir = (
        PROJECT_ROOT
        / "experiments"
        / "04_fusion"
        / "publication"
        / "results"
        / f"Run_PublicationFusion_{run_id}"
        / f"seed_{args.seed}"
        / args.variant
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    summary_path = result_dir / f"Fold{args.fold}_Summary.csv"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite completed task: {summary_path}")

    print("=" * 96)
    print("PUBLICATION-GRADE PAIRED FUSION COMPARISON V8")
    print(
        f"Variant={args.variant} ({config['label']}) group={config['group']} "
        f"fold={args.fold} seed={args.seed} epochs={args.epochs}"
    )
    print(f"Baseline={checkpoint_path}")
    print(f"Output={result_dir}")
    print("Selection=validation PCC; reported inference=standalone")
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
        coexp_features[cell] = (
            torch.stack(vectors).mean(dim=0)
            if vectors
            else torch.zeros(512, dtype=torch.float32)
        )

    def dataframe_to_graphs(frame):
        graphs = []
        for row in frame.itertuples(index=False, name=None):
            cell, drug, target = str(row[0]), str(row[1]), float(row[-1])
            if drug not in graph_dict or drug not in molgnet_dict or cell not in rma_dict:
                continue
            gene = torch.tensor(rma_dict[cell], dtype=torch.float32)
            coexp = coexp_features[cell].clone()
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

    train_frame, val_frame, test_frame = load_fold_dataframes(data_dir, args.fold)
    train_graphs = dataframe_to_graphs(train_frame)
    val_graphs = dataframe_to_graphs(val_frame)
    test_graphs = dataframe_to_graphs(test_frame)
    print(
        f"Pairs: train={len(train_graphs)} val={len(val_graphs)} test={len(test_graphs)}"
    )

    setup_seed(args.seed)
    collate = CollateFn()
    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(args.seed + 1009 * args.fold)
    train_loader = DataLoader(
        GraphDataset(train_graphs),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
        generator=sampler_generator,
    )
    val_loader = DataLoader(
        GraphDataset(val_graphs), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate
    )
    test_loader = DataLoader(
        GraphDataset(test_graphs), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate
    )
    val_real = np.asarray([graph.ic50.item() for graph in val_graphs], dtype=float)
    test_real = np.asarray([graph.ic50.item() for graph in test_graphs], dtype=float)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("A CUDA GPU is required")
    generator, encoder, gnn, discriminator = create_models(
        args.variant, gene_dim, device
    )
    checkpoint = load_gene_coexpression_checkpoint(checkpoint_path)
    loaded_count, missing_count, warmstart_mode = audited_warm_start(
        generator, encoder, checkpoint
    )
    print(
        f"Warm-start passed: mode={warmstart_mode} loaded={loaded_count} "
        f"variant_specific_missing={missing_count}"
    )

    optimizer_g = optim.Adam(
        [
            {"params": encoder.parameters(), "lr": 0.5 * LR_G},
            {"params": gnn.parameters(), "lr": LR_G},
            {"params": generator.parameters()},
        ],
        lr=LR_G,
    )
    optimizer_d = (
        None
        if discriminator is None
        else optim.Adam(discriminator.parameters(), lr=LR_D)
    )
    scheduler_g = torch.optim.lr_scheduler.StepLR(
        optimizer_g, step_size=30, gamma=0.5
    )
    criterion_mse = nn.MSELoss()
    criterion_gan = nn.BCEWithLogitsLoss()

    best_val_pcc = -float("inf")
    best_epoch = None
    best_val_metrics = None
    best_test_metrics = None
    best_test_pred = None
    checkpoint_out = result_dir / f"Best_{args.variant}_Fold{args.fold}.pkl"

    for epoch in range(args.epochs):
        generator.train()
        encoder.train()
        gnn.train()
        if discriminator is not None:
            discriminator.train()

        epoch_losses = []
        for pyg_batch, gene_features, coexp in train_loader:
            pyg_batch = pyg_batch.to(device)
            gene_features = gene_features.to(device)
            coexp = coexp.to(device)
            encoded_gene = encoder(gene_features)
            drug_features = gnn(
                pyg_batch.x, pyg_batch.edge_index, getattr(pyg_batch, "batch", None)
            )
            pred, latent = unpack_generator_output(
                generator(drug_features, pyg_batch, encoded_gene, coexp)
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
            epoch_losses.append(float(total_loss.detach().cpu()))

        scheduler_g.step()
        val_pred = evaluate(generator, encoder, gnn, val_loader, device)
        val_metrics = compute_metrics(val_real, val_pred)
        mark = ""
        if val_metrics["PCC"] > best_val_pcc:
            best_val_pcc = val_metrics["PCC"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            test_pred = evaluate(generator, encoder, gnn, test_loader, device)
            best_test_metrics = compute_metrics(test_real, test_pred)
            best_test_pred = test_pred.copy()
            mark = "BEST"
            if args.save_checkpoint:
                joblib.dump(
                    (
                        epoch,
                        generator,
                        encoder,
                        gnn,
                        {
                            "real": test_real,
                            "pred": test_pred,
                            "variant": args.variant,
                            "seed": args.seed,
                            "selection": "Validation_PCC",
                            "inference_mode": "standalone",
                        },
                    ),
                    checkpoint_out,
                )
        if mark or epoch % 5 == 0 or epoch == args.epochs - 1:
            test_text = (
                f" test={best_test_metrics['PCC']:.4f}"
                if best_test_metrics is not None
                else ""
            )
            print(
                f"Epoch {epoch:03d} loss={np.mean(epoch_losses):.6f} "
                f"val={val_metrics['PCC']:.4f}{test_text} {mark}"
            )

    if (
        best_epoch is None
        or best_val_metrics is None
        or best_test_metrics is None
        or best_test_pred is None
    ):
        raise RuntimeError("No valid validation-selected model was obtained")

    prediction_path = result_dir / f"Fold{args.fold}_Predictions.npz"
    np.savez_compressed(
        prediction_path,
        real=test_real.astype(np.float64),
        pred=best_test_pred.astype(np.float64),
    )

    trainable_parameters = sum(
        parameter.numel()
        for module in (generator, encoder, gnn, discriminator)
        for parameter in module.parameters()
        if parameter.requires_grad
    )
    total_parameters = sum(
        parameter.numel()
        for module in (generator, encoder, gnn, discriminator)
        for parameter in module.parameters()
    )

    row = {
        "Group": config["group"],
        "Variant": args.variant,
        "Label": config["label"],
        "Fold": args.fold,
        "Seed": args.seed,
        "Epochs_Configured": args.epochs,
        "Best_Epoch": best_epoch,
        "Val_PCC": best_val_metrics["PCC"],
        "Val_R2": best_val_metrics["R2"],
        "Val_RMSE": best_val_metrics["RMSE"],
        "Val_MSE": best_val_metrics["MSE"],
        "Test_PCC": best_test_metrics["PCC"],
        "Test_R2": best_test_metrics["R2"],
        "Test_RMSE": best_test_metrics["RMSE"],
        "Test_MSE": best_test_metrics["MSE"],
        "WarmStart_Mode": warmstart_mode,
        "WarmStart_Loaded_Keys": loaded_count,
        "WarmStart_VariantSpecific_Keys": missing_count,
        "Selection_Metric": "Val_PCC",
        "Inference_Mode": "standalone",
        "Checkpoint_Saved": bool(args.save_checkpoint),
        "Trainable_Parameters": trainable_parameters,
        "Total_Parameters": total_parameters,
        "Predictions_File": prediction_path.name,
    }
    pd.DataFrame([row]).to_csv(summary_path, index=False)
    print("=" * 96)
    print(pd.DataFrame([row]).to_string(index=False))
    print(f"Summary written: {summary_path}")


if __name__ == "__main__":
    main()
