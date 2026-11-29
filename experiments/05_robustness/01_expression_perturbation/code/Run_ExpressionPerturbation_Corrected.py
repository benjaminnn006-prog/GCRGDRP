#!/usr/bin/env python3
"""Auditable expression-noise evaluation aligned with formal blended inference."""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data


PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "PROJECT_ROOT").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.project_paths import GDSC_DATA_DIR, experiment_results_dir  # noqa: E402

from Model_DAE import Encoder  # noqa: E402
from Model_GNN import GNN  # noqa: E402
from Model_RegGAN import Generator  # noqa: E402


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def safe_token(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not value:
        raise ValueError("run ID must contain a letter or number")
    return value


def metrics(real, pred):
    real = np.asarray(real, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mse = mean_squared_error(real, pred)
    return {
        "PCC": pearsonr(real, pred)[0],
        "R2": r2_score(real, pred),
        "RMSE": float(np.sqrt(mse)),
        "MSE": mse,
    }


def build_coexpression(rma_dict, coexp_dict, top_k=256):
    cells = list(rma_dict)
    expression = torch.tensor([rma_dict[cell] for cell in cells], dtype=torch.float32)
    indices = torch.argsort(expression, dim=1, descending=True)
    result = {}
    for row, cell in enumerate(cells):
        selected = [int(i) for i in indices[row, :top_k] if int(i) in coexp_dict]
        if selected:
            result[cell] = torch.stack(
                [torch.tensor(coexp_dict[i], dtype=torch.float32) for i in selected]
            ).mean(dim=0)
        else:
            result[cell] = torch.zeros(512, dtype=torch.float32)
    return result


def collate(items):
    pyg = Batch.from_data_list(
        [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, ic50=g.ic50) for g in items]
    )
    gene = torch.stack([g.GEF for g in items])
    coexp = torch.stack([g.CoExp_Ft for g in items])
    return pyg, gene, coexp


def build_test_loader(batch_size):
    data_dir = Path(GDSC_DATA_DIR)
    rma = joblib.load(data_dir / "RMA_dict.pkl")
    graph_dict = joblib.load(data_dir / "GRAPH_dict.pkl")
    molgnet = joblib.load(data_dir / "MolGNet_dict.pkl")
    coexp = joblib.load(data_dir / "GeneCoExp_dict.pkl")
    coexp_features = build_coexpression(rma, coexp)
    frame = pd.read_csv(data_dir / "lenient_split_test.csv")
    graphs = []
    for _, row in frame.iterrows():
        cell, drug, response = str(row.iloc[0]), str(row.iloc[1]), float(row.iloc[-1])
        if cell not in rma or drug not in graph_dict:
            continue
        graph = graph_dict[drug]
        graphs.append(
            Data(
                x=molgnet[drug],
                edge_index=graph.edge_index,
                edge_attr=graph.edge_attr,
                GEF=torch.tensor(rma[cell], dtype=torch.float32),
                CoExp_Ft=coexp_features[cell],
                ic50=torch.tensor([response], dtype=torch.float32),
            )
        )
    return (
        DataLoader(graphs, batch_size=batch_size, shuffle=False, collate_fn=collate),
        len(next(iter(rma.values()))),
    )


def require_checkpoints(baseline_dir: Path, main_dir: Path) -> None:
    for fold in range(5):
        required = [
            baseline_dir / f"Best_Model_Fold{fold}.pkl",
            main_dir / f"Best_RegGAN_Fold{fold}.pkl",
        ]
        for path in required:
            if not path.is_file() or path.stat().st_size < 1_000_000:
                raise FileNotFoundError(f"Missing or implausibly small checkpoint: {path}")


def reconstruct_warmstart(fold, gene_dim, baseline_dir, model_seed):
    # Exact accepted-main initialization order: Encoder -> residual GNN -> Generator.
    setup_seed(model_seed)
    encoder = Encoder(gene_dim).to(DEVICE)
    gnn = GNN(in_ch=768, out_ch=768).to(DEVICE)
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
    checkpoint = joblib.load(baseline_dir / f"Best_Model_Fold{fold}.pkl")
    generator.load_state_dict(checkpoint[1].state_dict(), strict=True)
    encoder.load_state_dict(checkpoint[2].state_dict(), strict=True)
    return generator.eval(), encoder.eval(), gnn.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--main-result-dir", required=True)
    parser.add_argument("--noise-level", required=True, type=float)
    parser.add_argument("--replicate", required=True, type=int)
    parser.add_argument("--model-seed", type=int, default=14946934)
    parser.add_argument("--noise-seed", type=int, default=20260815)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--zero-tolerance", type=float, default=5e-4)
    args = parser.parse_args()

    if not 0.0 <= args.noise_level <= 0.2:
        raise ValueError("noise level must be between 0 and 0.2")
    if args.noise_level == 0 and args.replicate != 0:
        raise ValueError("zero-noise condition is run once with replicate 0")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    run_id = safe_token(args.run_id)
    baseline_dir = Path(args.baseline_dir).resolve()
    main_dir = Path(args.main_result_dir).resolve()
    require_checkpoints(baseline_dir, main_dir)
    loader, gene_dim = build_test_loader(args.batch_size)

    fold_rows = []
    for fold in range(5):
        warm_generator, warm_encoder, warm_gnn = reconstruct_warmstart(
            fold, gene_dim, baseline_dir, args.model_seed
        )
        blended_checkpoint = joblib.load(main_dir / f"Best_RegGAN_Fold{fold}.pkl")
        adv_generator = blended_checkpoint[1].to(DEVICE).eval()
        adv_encoder = blended_checkpoint[2].to(DEVICE).eval()
        adv_gnn = blended_checkpoint[3].to(DEVICE).eval()

        real, warm_pred, adv_pred = [], [], []
        # Reset before every fold so all five models see exactly the same noise.
        setup_seed(args.noise_seed + args.replicate * 1000 + int(round(args.noise_level * 1000)))
        with torch.no_grad():
            for pyg, gene, coexp in loader:
                pyg = pyg.to(DEVICE)
                gene = gene.to(DEVICE)
                coexp = coexp.to(DEVICE)
                if args.noise_level > 0:
                    gene = gene * (1.0 + torch.randn_like(gene) * args.noise_level)

                warm_gene = warm_encoder(gene)
                warm_drug = warm_gnn(pyg.x, pyg.edge_index, pyg.batch)
                pred_warm, _ = warm_generator(warm_drug, pyg, warm_gene, coexp)

                adv_gene = adv_encoder(gene)
                adv_drug = adv_gnn(pyg.x, pyg.edge_index, pyg.batch)
                pred_adv, _ = adv_generator(adv_drug, pyg, adv_gene, coexp)

                real.extend(pyg.ic50.view(-1).cpu().numpy().tolist())
                warm_pred.extend(pred_warm.view(-1).cpu().numpy().tolist())
                adv_pred.extend(pred_adv.view(-1).cpu().numpy().tolist())

        real = np.asarray(real)
        warm_pred = np.asarray(warm_pred)
        adv_pred = np.asarray(adv_pred)
        blended = 0.5 * (warm_pred + adv_pred)

        if args.noise_level == 0:
            saved = blended_checkpoint[4]
            saved_warm = np.asarray(saved["warmstart_reference_pred"])
            saved_blend = np.asarray(saved["blended_pred"])
            if np.max(np.abs(saved_warm - warm_pred)) > 1e-5:
                raise RuntimeError(f"Fold {fold} reconstructed warm-start reference does not match checkpoint")
            if np.max(np.abs(saved_blend - blended)) > 1e-5:
                raise RuntimeError(f"Fold {fold} reconstructed blend does not match checkpoint")

        row = {
            "Fold": fold,
            "Noise_Level": args.noise_level,
            "Replicate": args.replicate,
            "Noise_Seed": args.noise_seed,
        }
        for prefix, prediction in (
            ("WarmStart", warm_pred), ("AdversarialAtBlendSelection", adv_pred), ("Blended", blended)
        ):
            for name, value in metrics(real, prediction).items():
                row[f"{prefix}_{name}"] = value
        fold_rows.append(row)

    frame = pd.DataFrame(fold_rows)
    average = {"Fold": "Average", "Noise_Level": args.noise_level, "Replicate": args.replicate,
               "Noise_Seed": args.noise_seed}
    for column in frame.columns:
        if column not in {"Fold", "Noise_Level", "Replicate", "Noise_Seed"}:
            average[column] = frame[column].mean()
    output = pd.concat([frame, pd.DataFrame([average])], ignore_index=True)

    if args.noise_level == 0:
        main_summary = pd.read_csv(main_dir / "5Fold_RegGAN_Optimized_Summary.csv")
        expected = float(main_summary.loc[main_summary["Fold"].astype(str) == "Average", "Blended_Test_PCC"].iloc[0])
        observed = float(average["Blended_PCC"])
        if abs(expected - observed) > args.zero_tolerance:
            raise RuntimeError(f"Zero-noise PCC {observed:.6f} does not reproduce formal main {expected:.6f}")

    result_dir = (
        experiment_results_dir(__file__) / f"Run_ExpressionPerturbation_Corrected_{run_id}"
        / f"noise_{int(round(args.noise_level * 100)):03d}"
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    output_path = result_dir / f"Replicate{args.replicate}_Summary.csv"
    output.to_csv(output_path, index=False)
    print(output.to_string(index=False))
    print(f"Corrected expression perturbation task passed: {output_path}")


if __name__ == "__main__":
    main()
