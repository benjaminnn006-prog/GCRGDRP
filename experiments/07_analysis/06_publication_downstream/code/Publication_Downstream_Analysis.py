from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import mean_squared_error, r2_score


PROJECT_ROOT = next(
    path for path in Path(__file__).resolve().parents if (path / "PROJECT_ROOT").exists()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.project_paths import GDSC_DATA_DIR, MAIN_GCMG_RESULTS_DIR, resolve_latest_run


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
MAIN_CODE_DIR = PROJECT_ROOT / "experiments" / "01_main" / "02_gcmg_drp" / "code"
DEFAULT_CASE_DRUGS = [
    "Sunitinib",
    "Belinostat",
    "QL-X-138",
    "S-Trityl-L-cysteine",
]
EXPECTED_FOLDS = tuple(range(5))


def configure_plotting() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_main_result_dir(value: str | None) -> Path:
    if value:
        result_dir = Path(value).expanduser().resolve()
    else:
        result_dir = resolve_latest_run(
            MAIN_GCMG_RESULTS_DIR,
            "Best_RegGAN_Fold*.pkl",
            env_var="GCMG_REGGAN_DIR",
        )
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Main result directory is missing: {result_dir}")
    missing = [
        str(result_dir / f"Best_RegGAN_Fold{fold}.pkl")
        for fold in EXPECTED_FOLDS
        if not (result_dir / f"Best_RegGAN_Fold{fold}.pkl").is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing formal blended checkpoints: " + ", ".join(missing))
    return result_dir


def find_summary(result_dir: Path) -> Path:
    candidates = sorted(result_dir.glob("5Fold_RegGAN_Optimized_Summary.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one 5Fold_RegGAN_Optimized_Summary.csv in {result_dir}; found {len(candidates)}"
        )
    return candidates[0]


def select_representative_fold(result_dir: Path) -> dict[str, object]:
    summary_path = find_summary(result_dir)
    summary = pd.read_csv(summary_path)
    fold_rows = summary[pd.to_numeric(summary["Fold"], errors="coerce").notna()].copy()
    fold_rows["Fold"] = fold_rows["Fold"].astype(int)
    fold_rows = fold_rows[fold_rows["Fold"].isin(EXPECTED_FOLDS)]
    if sorted(fold_rows["Fold"].tolist()) != list(EXPECTED_FOLDS):
        raise ValueError("The formal summary does not contain exactly folds 0-4.")
    metric = "Blended_Val_PCC" if "Blended_Val_PCC" in fold_rows.columns else "Val_PCC"
    values = pd.to_numeric(fold_rows[metric], errors="raise")
    median = float(values.median())
    ranked = fold_rows.assign(_distance=(values - median).abs()).sort_values(
        ["_distance", "Fold"], ascending=[True, True]
    )
    selected = ranked.iloc[0]
    return {
        "fold": int(selected["Fold"]),
        "selection_metric": metric,
        "selection_value": float(selected[metric]),
        "median_validation_value": median,
        "rule": "closest_to_median_validation_PCC_test_metrics_not_used",
        "summary_path": str(summary_path),
    }


def import_checkpoint_modules() -> None:
    code_dir = str(MAIN_CODE_DIR)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    __import__("Model_MHA")
    __import__("Model_DAE")
    __import__("Model_GNN")
    __import__("Model_RegGAN")


def load_checkpoint(result_dir: Path, fold: int):
    import_checkpoint_modules()
    checkpoint_path = result_dir / f"Best_RegGAN_Fold{fold}.pkl"
    checkpoint = joblib.load(checkpoint_path)
    if not (isinstance(checkpoint, tuple) and len(checkpoint) >= 5):
        raise ValueError(f"Unexpected checkpoint tuple: {checkpoint_path}")
    if not isinstance(checkpoint[4], dict):
        raise ValueError(f"Checkpoint prediction payload is not a dictionary: {checkpoint_path}")
    return checkpoint_path, checkpoint


def safe_pcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    return float(pearsonr(y_true, y_pred).statistic)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "PCC": safe_pcc(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(math.sqrt(mse)),
        "MSE": mse,
        "MAE": float(np.mean(np.abs(y_pred - y_true))),
        "Bias": float(np.mean(y_pred - y_true)),
    }


def group_metrics(aligned: pd.DataFrame, group_column: str, minimum_pairs: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for name, group in aligned.groupby(group_column, sort=False):
        if len(group) < minimum_pairs:
            continue
        metrics = regression_metrics(
            group["Real"].to_numpy(dtype=float), group["Pred"].to_numpy(dtype=float)
        )
        rows.append({group_column: name, "N": int(len(group)), **metrics})
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(f"No {group_column} groups meet the minimum-pair threshold.")
    return table.sort_values(["PCC", "N"], ascending=[False, False]).reset_index(drop=True)


def load_formal_ensemble(result_dir: Path, test_csv: Path) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    test = pd.read_csv(test_csv)
    required = {"Cell", "Drug", "IC50"}
    if not required.issubset(test.columns):
        raise ValueError(f"Test CSV must contain {sorted(required)}; found {list(test.columns)}")
    if test.duplicated(["Cell", "Drug"]).any():
        raise ValueError("Duplicate Cell-Drug pairs were found in the held-out test CSV.")

    expected_real = test["IC50"].to_numpy(dtype=float)
    fold_predictions = []
    provenance = []
    reference_real = None
    for fold in EXPECTED_FOLDS:
        checkpoint_path, checkpoint = load_checkpoint(result_dir, fold)
        payload = checkpoint[4]
        real = np.asarray(payload.get("real"), dtype=float).reshape(-1)
        prediction_key = "blended_pred" if "blended_pred" in payload else "pred"
        pred = np.asarray(payload.get(prediction_key), dtype=float).reshape(-1)
        if len(real) != len(test) or len(pred) != len(test):
            raise ValueError(
                f"Fold {fold} length mismatch: test={len(test)}, real={len(real)}, pred={len(pred)}"
            )
        if not np.isfinite(real).all() or not np.isfinite(pred).all():
            raise ValueError(f"Fold {fold} contains non-finite real/pred values.")
        if not np.allclose(real, expected_real, atol=1e-6, rtol=0):
            raise ValueError(f"Fold {fold} checkpoint labels are not aligned with lenient_split_test.csv.")
        if reference_real is not None and not np.array_equal(real, reference_real):
            raise ValueError(f"Fold {fold} labels differ from Fold 0 labels.")
        reference_real = real.copy()
        fold_predictions.append(pred)
        provenance.append(
            {
                "fold": fold,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": sha256(checkpoint_path),
                "epoch": int(checkpoint[0]),
                "prediction_key": prediction_key,
                "selection_metric": payload.get("selection_metric", "unknown"),
            }
        )
        del checkpoint, payload
        gc.collect()

    matrix = np.vstack(fold_predictions)
    aligned = pd.DataFrame(
        {
            "RowIndex": np.arange(len(test), dtype=int),
            "CellLine": test["Cell"].astype(str).to_numpy(),
            "Drug": test["Drug"].astype(str).to_numpy(),
            "Real": expected_real,
            "Pred": matrix.mean(axis=0),
            "PredSD": matrix.std(axis=0, ddof=1),
        }
    )
    for fold in EXPECTED_FOLDS:
        aligned[f"Fold{fold}_Pred"] = matrix[fold]
    return aligned, provenance


def plot_cell_reliability(cell_metrics: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    panels = [
        ("A", "PCC", "Cell-line PCC", "#3C6E71"),
        ("B", "RMSE", "Cell-line RMSE", "#7A9A3D"),
        ("C", "Bias", "Cell-line bias", "#B24C3D"),
    ]
    for ax, (label, column, xlabel, color) in zip(axes, panels):
        values = cell_metrics[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Cell-line metric {column} contains non-finite values; refusing silent exclusion.")
        ax.hist(values, bins=30, color=color, edgecolor="white", linewidth=0.35, alpha=0.85)
        ax.axvline(float(np.median(values)), color="#333333", linestyle="--", linewidth=1.0)
        if column == "Bias":
            ax.axvline(0, color="#777777", linestyle=":", linewidth=0.9)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Cell-line count")
    save_figure(fig, output_dir / "Figure_CellLineWise_Reliability")
    plt.close(fig)


def plot_drug_reliability(drug_metrics: pd.DataFrame, output_dir: Path, top_n: int) -> None:
    top = drug_metrics.head(top_n).iloc[::-1]
    pcc_values = drug_metrics["PCC"].to_numpy(dtype=float)
    if not np.isfinite(pcc_values).all():
        raise ValueError("Drug-wise PCC contains non-finite values; refusing silent exclusion.")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    axes[0].hist(pcc_values, bins=20, color="#4C78A8", edgecolor="white")
    axes[0].axvline(drug_metrics["PCC"].median(), color="#333333", linestyle="--", linewidth=1)
    axes[0].set_title("A", loc="left", fontweight="bold")
    axes[0].set_xlabel("Drug-wise PCC")
    axes[0].set_ylabel("Compound count")
    axes[1].barh(top["Drug"], top["PCC"], color="#55A868")
    axes[1].set_title("B", loc="left", fontweight="bold")
    axes[1].set_xlabel("Drug-wise PCC")
    axes[1].grid(axis="x", linestyle="--", alpha=0.25)
    save_figure(fig, output_dir / "Figure_DrugWise_Reliability")
    plt.close(fig)


def plot_case_studies(aligned: pd.DataFrame, selected: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.2), constrained_layout=True)
    for panel_index, (ax, row) in enumerate(zip(axes.flat, selected.itertuples(index=False))):
        drug = str(row.Drug)
        group = aligned[aligned["Drug"] == drug]
        real = group["Real"].to_numpy(dtype=float)
        pred = group["Pred"].to_numpy(dtype=float)
        lower = float(min(real.min(), pred.min()) - 0.02)
        upper = float(max(real.max(), pred.max()) + 0.02)
        fit = np.polyfit(real, pred, 1)
        xs = np.linspace(lower, upper, 100)
        ax.scatter(real, pred, s=24, color="#3C6E71", edgecolor="white", linewidth=0.3, alpha=0.8)
        ax.plot([lower, upper], [lower, upper], color="#555555", linestyle="--", linewidth=0.9)
        ax.plot(xs, fit[0] * xs + fit[1], color="#B24C3D", linewidth=1.1)
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{chr(65 + panel_index)}  {drug}", loc="left", fontweight="bold")
        ax.set_xlabel("Measured response")
        ax.set_ylabel("Predicted response")
        ax.text(
            0.04,
            0.96,
            f"N = {int(row.N)}\nPCC = {float(row.PCC):.3f}\nRMSE = {float(row.RMSE):.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D0D0D0"),
        )
    save_figure(fig, output_dir / "Figure_SelectedCompound_CaseStudies")
    plt.close(fig)


def plot_prediction_diagnostics(aligned: pd.DataFrame, output_dir: Path) -> None:
    real = aligned["Real"].to_numpy(dtype=float)
    pred = aligned["Pred"].to_numpy(dtype=float)
    residual = pred - real
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), constrained_layout=True)
    hb = axes[0].hexbin(real, pred, gridsize=55, mincnt=1, cmap="viridis", linewidths=0)
    lower = float(min(real.min(), pred.min()))
    upper = float(max(real.max(), pred.max()))
    axes[0].plot([lower, upper], [lower, upper], "--", color="#555555", linewidth=0.9)
    axes[0].set_title("A", loc="left", fontweight="bold")
    axes[0].set_xlabel("Measured response")
    axes[0].set_ylabel("Five-fold ensemble prediction")
    fig.colorbar(hb, ax=axes[0], label="Pair count", fraction=0.05, pad=0.02)
    axes[1].hist(residual, bins=70, density=True, color="#3C6E71", edgecolor="white")
    axes[1].axvline(0, color="#555555", linestyle="--", linewidth=0.9)
    axes[1].axvline(residual.mean(), color="#B24C3D", linewidth=1.1)
    axes[1].set_title("B", loc="left", fontweight="bold")
    axes[1].set_xlabel("Residual (predicted - measured)")
    axes[1].set_ylabel("Density")
    save_figure(fig, output_dir / "Figure_Prediction_Diagnostics")
    plt.close(fig)


def command_prepare(args: argparse.Namespace) -> None:
    configure_plotting()
    result_dir = resolve_main_result_dir(args.main_result_dir)
    test_csv = Path(args.test_csv).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    aligned, provenance = load_formal_ensemble(result_dir, test_csv)
    overall = regression_metrics(aligned["Real"].to_numpy(), aligned["Pred"].to_numpy())
    cell = group_metrics(aligned, "CellLine", args.min_pairs)
    drug = group_metrics(aligned, "Drug", args.min_pairs)

    selected_rows = []
    for drug_name in args.case_drugs:
        match = drug[drug["Drug"] == drug_name]
        if match.empty:
            raise ValueError(
                f"Pre-specified case compound {drug_name!r} is absent or has fewer than {args.min_pairs} pairs."
            )
        selected_rows.append(match.iloc[0].to_dict())
    selected = pd.DataFrame(selected_rows)

    aligned.to_csv(output_dir / "FiveFold_Blended_AlignedPredictions.csv", index=False)
    cell.to_csv(output_dir / "CellLineWise_Performance.csv", index=False)
    drug.to_csv(output_dir / "DrugWise_Performance.csv", index=False)
    drug.head(args.top_n).to_csv(output_dir / f"DrugWise_Top{args.top_n}.csv", index=False)
    selected.to_csv(output_dir / "Selected_Cases.csv", index=False)

    representative = select_representative_fold(result_dir)
    pd.DataFrame([representative]).to_csv(output_dir / "Representative_Fold.csv", index=False)
    metadata = {
        "analysis": "publication_downstream_prepare",
        "inference_mode": "five_fold_mean_of_blended_predictions",
        "test_pairs": int(len(aligned)),
        "minimum_pairs_per_entity": int(args.min_pairs),
        "pre_specified_case_drugs": list(args.case_drugs),
        "overall_metrics": overall,
        "main_result_dir": str(result_dir),
        "test_csv": str(test_csv),
        "representative_fold": representative,
        "checkpoints": provenance,
        "interpretation_boundary": "Selected cases are descriptive illustrations; they do not establish causal atom importance.",
    }
    (output_dir / "Analysis_Manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame([overall]).to_csv(output_dir / "Overall_Ensemble_Metrics.csv", index=False)

    plot_cell_reliability(cell, output_dir)
    plot_drug_reliability(drug, output_dir, args.top_n)
    plot_case_studies(aligned, selected, output_dir)
    plot_prediction_diagnostics(aligned, output_dir)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def prepare_coexpression_features(rma_dict: dict, coexp_dict: dict, top_k: int = 256) -> dict:
    import torch

    cells = list(rma_dict.keys())
    expression = torch.tensor([rma_dict[cell] for cell in cells], dtype=torch.float32)
    _, indices = torch.sort(expression, descending=True)
    features = {}
    for row_index, cell in enumerate(cells):
        total = torch.zeros(512, dtype=torch.float32)
        count = 0
        for column_index in range(min(top_k, indices.shape[1])):
            gene_index = int(indices[row_index, column_index])
            if gene_index in coexp_dict:
                total += torch.tensor(coexp_dict[gene_index], dtype=torch.float32)
                count += 1
        features[cell] = (total / count).tolist() if count else total.tolist()
    return features


def load_feature_dependencies():
    import torch
    from torch.utils.data import Dataset
    from torch_geometric.data import Batch, Data

    graph_dict = joblib.load(GDSC_DATA_DIR / "GRAPH_dict.pkl")
    molgnet_dict = joblib.load(GDSC_DATA_DIR / "MolGNet_dict.pkl")
    rma_dict = joblib.load(GDSC_DATA_DIR / "RMA_dict.pkl")
    coexp_dict = joblib.load(GDSC_DATA_DIR / "GeneCoExp_dict.pkl")
    coexp_features = prepare_coexpression_features(rma_dict, coexp_dict)

    class PairDataset(Dataset):
        def __init__(self, frame: pd.DataFrame):
            self.items = []
            missing = []
            for row in frame.itertuples(index=False):
                cell = str(row.Cell)
                drug = str(row.Drug)
                if drug not in graph_dict or drug not in molgnet_dict or cell not in rma_dict:
                    missing.append((cell, drug))
                    continue
                graph = graph_dict[drug]
                self.items.append(
                    {
                        "cell": cell,
                        "drug": drug,
                        "data": Data(
                            x=molgnet_dict[drug],
                            edge_index=graph.edge_index,
                            edge_attr=graph.edge_attr,
                            ic50=torch.tensor([float(row.IC50)], dtype=torch.float32),
                            gene=torch.tensor(rma_dict[cell], dtype=torch.float32),
                            coexp=torch.tensor(coexp_features[cell], dtype=torch.float32),
                        ),
                    }
                )
            if missing:
                raise ValueError(f"Feature dictionaries are missing {len(missing)} requested test pairs.")

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return self.items[index]

    class PairCollator:
        def __call__(self, items):
            batch = Batch.from_data_list(
                [
                    Data(
                        x=item["data"].x,
                        edge_index=item["data"].edge_index,
                        edge_attr=item["data"].edge_attr,
                        ic50=item["data"].ic50,
                    )
                    for item in items
                ]
            )
            gene = torch.stack([item["data"].gene for item in items])
            coexp = torch.stack([item["data"].coexp for item in items])
            cells = [item["cell"] for item in items]
            drugs = [item["drug"] for item in items]
            return batch, gene, coexp, cells, drugs

    return graph_dict, molgnet_dict, rma_dict, PairDataset, PairCollator


def load_representative_model(result_dir: Path, device):
    representative = select_representative_fold(result_dir)
    checkpoint_path, checkpoint = load_checkpoint(result_dir, int(representative["fold"]))
    generator = checkpoint[1].to(device).eval()
    encoder = checkpoint[2].to(device).eval()
    gnn = checkpoint[3].to(device).eval()
    return representative, checkpoint_path, encoder, gnn, generator


def load_selected_drugs(prepare_dir: Path) -> list[str]:
    selected_path = prepare_dir / "Selected_Cases.csv"
    if not selected_path.is_file():
        raise FileNotFoundError(f"Run prepare first; missing {selected_path}")
    selected = pd.read_csv(selected_path)
    drugs = selected["Drug"].astype(str).tolist()
    if len(drugs) != 4 or len(set(drugs)) != 4:
        raise ValueError("Selected_Cases.csv must contain exactly four unique compounds.")
    return drugs


def command_attention(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as functional
    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from torch.utils.data import DataLoader
    from torch_geometric.utils import to_dense_batch

    configure_plotting()
    result_dir = resolve_main_result_dir(args.main_result_dir)
    prepare_dir = Path(args.prepare_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_drugs = load_selected_drugs(prepare_dir)
    test = pd.read_csv(args.test_csv)
    selected_test = test[test["Drug"].astype(str).isin(selected_drugs)].copy()
    if args.max_pairs_per_drug:
        selected_test = selected_test.groupby("Drug", sort=False).head(args.max_pairs_per_drug)

    graph_dict, molgnet_dict, _, PairDataset, PairCollator = load_feature_dependencies()
    dataset = PairDataset(selected_test)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=PairCollator())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA was required but is unavailable.")
    representative, checkpoint_path, encoder, gnn, generator = load_representative_model(
        result_dir, device
    )

    branch_values = {
        "GeneQuery": defaultdict(list),
        "CoexpressionQuery": defaultdict(list),
        "Combined": defaultdict(list),
    }
    pair_counts = defaultdict(int)
    with torch.no_grad():
        for graph_batch, gene, coexp, _, drugs in loader:
            graph_batch = graph_batch.to(device)
            gene = gene.to(device)
            coexp = coexp.to(device)
            gene_encoded = encoder(gene)
            drug_features = gnn(graph_batch.x, graph_batch.edge_index, graph_batch.batch)
            dense_drug, mask = to_dense_batch(drug_features, graph_batch.batch)
            layer = generator.attention_layer
            query_gene = functional.relu(layer.fc_layer_gene(gene_encoded)).unsqueeze(1)
            query_coexp = functional.relu(layer.fc_layer_coexp(coexp)).unsqueeze(1)
            attention_mask = mask.unsqueeze(1).unsqueeze(1)
            _, attention_gene = layer.attention_0(
                query_gene, dense_drug, dense_drug, attention_mask
            )
            _, attention_coexp = layer.attention_1(
                query_coexp, dense_drug, dense_drug, attention_mask
            )
            attention_gene = attention_gene[:, 0, 0, :].cpu().numpy()
            attention_coexp = attention_coexp[:, 0, 0, :].cpu().numpy()
            mask_np = mask.cpu().numpy()
            for index, drug in enumerate(drugs):
                node_count = int(mask_np[index].sum())
                gene_values = attention_gene[index, :node_count]
                coexp_values = attention_coexp[index, :node_count]
                branch_values["GeneQuery"][drug].append(gene_values)
                branch_values["CoexpressionQuery"][drug].append(coexp_values)
                branch_values["Combined"][drug].append(0.5 * (gene_values + coexp_values))
                pair_counts[drug] += 1

    smiles_dict = joblib.load(GDSC_DATA_DIR / "SMILES_dict.pkl")
    summary_rows = []
    combined_by_drug = {}
    for drug in selected_drugs:
        if pair_counts[drug] == 0:
            raise ValueError(f"No held-out test pairs were found for {drug}.")
        molecule = Chem.MolFromSmiles(smiles_dict[drug])
        if molecule is None:
            raise ValueError(f"Invalid SMILES for {drug}.")
        atom_count = molecule.GetNumAtoms()
        graph_node_count = int(molgnet_dict[drug].shape[0])
        if graph_node_count != atom_count:
            raise ValueError(
                f"Atom/node mismatch for {drug}: graph={graph_node_count}, RDKit={atom_count}"
            )
        branch_means = {}
        for branch, drug_map in branch_values.items():
            matrix = np.vstack(drug_map[drug])
            if matrix.shape[1] != atom_count:
                raise ValueError(f"Attention width mismatch for {drug}: {matrix.shape[1]} vs {atom_count}")
            mean = matrix.mean(axis=0)
            std = matrix.std(axis=0, ddof=1) if len(matrix) > 1 else np.zeros(atom_count)
            branch_means[branch] = mean
            for atom_index, (mean_value, std_value) in enumerate(zip(mean, std)):
                summary_rows.append(
                    {
                        "Drug": drug,
                        "Branch": branch,
                        "AtomIndex": atom_index,
                        "AtomSymbol": molecule.GetAtomWithIdx(atom_index).GetSymbol(),
                        "MeanAttention": float(mean_value),
                        "SDAttention": float(std_value),
                        "HeldOutPairs": int(pair_counts[drug]),
                        "RepresentativeFold": int(representative["fold"]),
                    }
                )
        combined_by_drug[drug] = branch_means["Combined"]

    attention_table = pd.DataFrame(summary_rows)
    attention_table["RelativeAttention"] = attention_table.groupby(
        ["Drug", "Branch"]
    )["MeanAttention"].transform(
        lambda values: (values - values.min()) / (values.max() - values.min() + 1e-12)
    )
    attention_table.to_csv(output_dir / "AtomLevel_Attention.csv", index=False)

    def draw_molecule(drug: str, weights: np.ndarray):
        molecule = Chem.MolFromSmiles(smiles_dict[drug])
        rdDepictor.Compute2DCoords(molecule)
        relative = (weights - weights.min()) / (weights.max() - weights.min() + 1e-12)
        cmap = plt.get_cmap("YlOrRd")
        atom_colors = {index: tuple(cmap(float(value))[:3]) for index, value in enumerate(relative)}
        atom_radii = {index: 0.20 + 0.30 * float(value) for index, value in enumerate(relative)}
        drawer = rdMolDraw2D.MolDraw2DCairo(1000, 760)
        options = drawer.drawOptions()
        options.clearBackground = False
        options.padding = 0.22
        drawer.DrawMolecule(
            molecule,
            highlightAtoms=list(range(molecule.GetNumAtoms())),
            highlightAtomColors=atom_colors,
            highlightAtomRadii=atom_radii,
        )
        drawer.FinishDrawing()
        return Image.open(BytesIO(drawer.GetDrawingText())).convert("RGBA")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), constrained_layout=True)
    for panel_index, (ax, drug) in enumerate(zip(axes.flat, selected_drugs)):
        ax.imshow(draw_molecule(drug, combined_by_drug[drug]))
        ax.axis("off")
        ax.set_title(
            f"{chr(65 + panel_index)}  {drug} (n={pair_counts[drug]})",
            loc="left",
            fontweight="bold",
            fontsize=9,
        )
    scalar = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap="YlOrRd")
    colorbar = fig.colorbar(scalar, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    colorbar.set_label("Relative mean attention")
    save_figure(fig, output_dir / "Figure_Molecular_Attention")
    plt.close(fig)

    metadata = {
        "analysis": "molecular_attention",
        "model_component": "adversarial_predictor_inside_blended_selected_checkpoint",
        "attention_aggregation": "equal_mean_of_gene_and_coexpression_query_attention_then_mean_across_test_cell_lines",
        "selected_drugs": selected_drugs,
        "pair_counts": dict(pair_counts),
        "representative_fold": representative,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "interpretation_boundary": "Attention is descriptive model allocation, not causal atom importance.",
    }
    (output_dir / "Attention_Manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def command_latent(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader

    configure_plotting()
    result_dir = resolve_main_result_dir(args.main_result_dir)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(args.test_csv)
    if args.max_pairs:
        test = test.iloc[: args.max_pairs].copy()
    _, _, _, PairDataset, PairCollator = load_feature_dependencies()
    dataset = PairDataset(test)
    if len(dataset) != len(test):
        raise ValueError(f"Latent dataset lost pairs: requested={len(test)}, constructed={len(dataset)}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=PairCollator())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA was required but is unavailable.")
    representative, checkpoint_path, encoder, gnn, generator = load_representative_model(
        result_dir, device
    )

    latent_parts = []
    response_parts = []
    cells = []
    drugs = []
    with torch.no_grad():
        for graph_batch, gene, coexp, batch_cells, batch_drugs in loader:
            graph_batch = graph_batch.to(device)
            gene = gene.to(device)
            coexp = coexp.to(device)
            gene_encoded = encoder(gene)
            drug_features = gnn(graph_batch.x, graph_batch.edge_index, graph_batch.batch)
            _, latent = generator(drug_features, graph_batch, gene_encoded, coexp)
            latent_parts.append(latent.cpu().numpy())
            response_parts.append(graph_batch.ic50.cpu().numpy().reshape(-1))
            cells.extend(batch_cells)
            drugs.extend(batch_drugs)
    latent_matrix = np.concatenate(latent_parts, axis=0)
    responses = np.concatenate(response_parts)
    if len(latent_matrix) != len(test) or len(responses) != len(test):
        raise ValueError("Latent output length does not match the requested held-out test data.")

    pca_dimensions = min(50, latent_matrix.shape[1], latent_matrix.shape[0] - 1)
    pca = PCA(n_components=pca_dimensions, random_state=args.random_state)
    pca_matrix = pca.fit_transform(latent_matrix)
    tsne = TSNE(
        n_components=2,
        perplexity=args.perplexity,
        init="pca",
        learning_rate="auto",
        random_state=args.random_state,
    )
    embedding = tsne.fit_transform(pca_matrix)
    source = pd.DataFrame(
        {
            "RowIndex": np.arange(len(test), dtype=int),
            "CellLine": cells,
            "Drug": drugs,
            "MeasuredResponse": responses,
            "tSNE1": embedding[:, 0],
            "tSNE2": embedding[:, 1],
            "RepresentativeFold": int(representative["fold"]),
        }
    )
    source.to_csv(output_dir / "Latent_tSNE_SourceData.csv", index=False)
    np.savez_compressed(
        output_dir / "Latent_Features.npz",
        latent=latent_matrix,
        measured_response=responses,
        row_index=np.arange(len(test), dtype=int),
    )

    fig, ax = plt.subplots(figsize=(4.7, 3.9), constrained_layout=True)
    scatter = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=responses,
        cmap="Spectral_r",
        s=5,
        alpha=0.65,
        edgecolors="none",
        rasterized=True,
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_xticks([])
    ax.set_yticks([])
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.05, pad=0.03)
    colorbar.set_label("Measured normalized response")
    save_figure(fig, output_dir / "Figure_Latent_tSNE")
    plt.close(fig)

    metadata = {
        "analysis": "latent_tsne",
        "test_pairs": int(len(test)),
        "latent_dimensions": int(latent_matrix.shape[1]),
        "pca_dimensions_before_tsne": int(pca_dimensions),
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "tsne_perplexity": float(args.perplexity),
        "random_state": int(args.random_state),
        "representative_fold": representative,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "interpretation_boundary": "t-SNE supports qualitative local-pattern visualization; global distances are not inferential evidence.",
    }
    (output_dir / "Latent_Manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def command_validate(args: argparse.Namespace) -> None:
    from PIL import Image

    prepare_dir = Path(args.prepare_dir).expanduser().resolve()
    attention_dir = Path(args.attention_dir).expanduser().resolve()
    latent_dir = Path(args.latent_dir).expanduser().resolve()
    report_path = Path(args.report).expanduser().resolve()
    errors = []
    notes = []

    try:
        aligned = pd.read_csv(prepare_dir / "FiveFold_Blended_AlignedPredictions.csv")
        if len(aligned) != args.expected_pairs:
            errors.append(f"prepare pair count {len(aligned)} != {args.expected_pairs}")
        if aligned[["Real", "Pred"]].isna().any().any():
            errors.append("prepare predictions contain missing values")
        notes.append(f"prepare_pairs={len(aligned)}")
    except Exception as exc:
        errors.append(f"prepare validation failed: {exc}")

    try:
        attention = pd.read_csv(attention_dir / "AtomLevel_Attention.csv")
        if attention["Drug"].nunique() != 4:
            errors.append("attention does not contain four compounds")
        combined = attention[attention["Branch"] == "Combined"]
        sums = combined.groupby("Drug")["MeanAttention"].sum()
        if not np.allclose(sums.to_numpy(), 1.0, atol=1e-5):
            errors.append(f"combined attention sums are not one: {sums.to_dict()}")
        notes.append(f"attention_compounds={attention['Drug'].nunique()}")
    except Exception as exc:
        errors.append(f"attention validation failed: {exc}")

    try:
        latent = pd.read_csv(latent_dir / "Latent_tSNE_SourceData.csv")
        if len(latent) != args.expected_latent_pairs:
            errors.append(f"latent pair count {len(latent)} != {args.expected_latent_pairs}")
        if not np.isfinite(latent[["tSNE1", "tSNE2"]].to_numpy()).all():
            errors.append("latent coordinates contain non-finite values")
        notes.append(f"latent_pairs={len(latent)}")
    except Exception as exc:
        errors.append(f"latent validation failed: {exc}")

    figure_stems = [
        prepare_dir / "Figure_CellLineWise_Reliability",
        prepare_dir / "Figure_DrugWise_Reliability",
        prepare_dir / "Figure_SelectedCompound_CaseStudies",
        prepare_dir / "Figure_Prediction_Diagnostics",
        attention_dir / "Figure_Molecular_Attention",
        latent_dir / "Figure_Latent_tSNE",
    ]
    for stem in figure_stems:
        for extension in ["pdf", "svg", "png", "tiff"]:
            path = stem.with_suffix(f".{extension}")
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"missing or empty figure: {path}")
        tiff = stem.with_suffix(".tiff")
        if tiff.is_file():
            with Image.open(tiff) as image:
                if min(image.size) < 1200:
                    errors.append(f"TIFF resolution is too small: {tiff} {image.size}")

    status = "PASSED" if not errors else "FAILED"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "Downstream publication analysis validation: "
        + status
        + "\n"
        + "\n".join(notes)
        + ("\nErrors:\n" + "\n".join(errors) if errors else "\nNo validation errors.\n"),
        encoding="utf-8",
    )
    print(report_path.read_text(encoding="utf-8"))
    if errors:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Publication-grade GCMG-DRP downstream analyses.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--main-result-dir")
    prepare.add_argument("--test-csv", default=str(GDSC_DATA_DIR / "lenient_split_test.csv"))
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--min-pairs", type=int, default=15)
    prepare.add_argument("--top-n", type=int, default=10)
    prepare.add_argument("--case-drugs", nargs=4, default=DEFAULT_CASE_DRUGS)
    prepare.set_defaults(func=command_prepare)

    attention = subparsers.add_parser("attention")
    attention.add_argument("--main-result-dir")
    attention.add_argument("--prepare-dir", required=True)
    attention.add_argument("--test-csv", default=str(GDSC_DATA_DIR / "lenient_split_test.csv"))
    attention.add_argument("--output-dir", required=True)
    attention.add_argument("--batch-size", type=int, default=64)
    attention.add_argument("--max-pairs-per-drug", type=int)
    attention.add_argument("--require-cuda", action="store_true")
    attention.set_defaults(func=command_attention)

    latent = subparsers.add_parser("latent")
    latent.add_argument("--main-result-dir")
    latent.add_argument("--test-csv", default=str(GDSC_DATA_DIR / "lenient_split_test.csv"))
    latent.add_argument("--output-dir", required=True)
    latent.add_argument("--batch-size", type=int, default=64)
    latent.add_argument("--max-pairs", type=int)
    latent.add_argument("--perplexity", type=float, default=40.0)
    latent.add_argument("--random-state", type=int, default=42)
    latent.add_argument("--require-cuda", action="store_true")
    latent.set_defaults(func=command_latent)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--prepare-dir", required=True)
    validate.add_argument("--attention-dir", required=True)
    validate.add_argument("--latent-dir", required=True)
    validate.add_argument("--expected-pairs", type=int, required=True)
    validate.add_argument("--expected-latent-pairs", type=int, required=True)
    validate.add_argument("--report", required=True)
    validate.set_defaults(func=command_validate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
