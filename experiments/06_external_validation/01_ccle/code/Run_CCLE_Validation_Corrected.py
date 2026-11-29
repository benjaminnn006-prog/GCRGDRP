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
    experiment_results_dir,
)
# ----------------------------------------------------------------

import argparse
import os
import random
import re
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import gaussian_kde, pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import Dataset
from torch_geometric.data import Data

try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

from Model_DAE import Encoder
from Model_GNN import GNN
from Model_RegGAN import Generator


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = str(GDSC_DATA_DIR)

CCLE_EXP_PATH = str(CCLE_DATA_DIR / 'CCLE_Expression.csv')
CCLE_IC50_PATH = str(CCLE_DATA_DIR / 'CCLE_IC50.csv')
GENE_LIST_PATH = str(GDSC_DATA_DIR / 'gene_list_sel.txt')
GRAPH_DICT_PATH = str(GDSC_DATA_DIR / 'GRAPH_dict.pkl')
MOLGNET_DICT_PATH = str(GDSC_DATA_DIR / 'MolGNet_dict.pkl')
GENECOEXP_DICT_PATH = str(GDSC_DATA_DIR / 'GeneCoExp_dict.pkl')

def parse_args():
    parser = argparse.ArgumentParser(description="Corrected, auditable CCLE external validation")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--main-result-dir", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--expression-scaling", choices=("historical_zscore", "direct"), required=True)
    parser.add_argument("--model-seed", type=int, default=14946934)
    parser.add_argument("--expected-pairs", type=int, default=40077)
    parser.add_argument("--expected-cells", type=int, default=727)
    parser.add_argument("--expected-drugs", type=int, default=93)
    return parser.parse_args()


ARGS = parse_args()
if not all(ch.isalnum() or ch in "._-" for ch in ARGS.run_id):
    raise ValueError(f"Invalid run ID: {ARGS.run_id}")
REGGAN_RESULT_DIR = str(_Path(ARGS.main_result_dir).resolve())
BASELINE_RESULT_DIR = str(_Path(ARGS.baseline_dir).resolve())

BATCH_SIZE = 64
GENE_ADD_NUM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = str(
    experiment_results_dir(__file__)
    / f"Run_CCLE_Corrected_{ARGS.run_id}_{ARGS.expression_scaling}"
)
if os.path.exists(OUT_DIR):
    raise FileExistsError(f"Refusing to overwrite an existing CCLE run: {OUT_DIR}")
os.makedirs(OUT_DIR)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]


def clean_gene_name(column_name):
    match = re.match(r"^(.+?)\s+\(\d+\)$", str(column_name))
    return match.group(1).upper() if match else str(column_name).upper()


def load_gene_list():
    with open(GENE_LIST_PATH, "r", encoding="utf-8") as handle:
        genes = [line.strip().upper() for line in handle if line.strip()]
    if not genes:
        raise RuntimeError("gene_list_sel.txt is empty.")
    return genes


def build_expression_matrix(gene_list):
    print("[*] Aligning CCLE expression matrix to the GDSC training gene order...")
    header = pd.read_csv(CCLE_EXP_PATH, nrows=0).columns.tolist()
    gene_to_column = {}
    for column in header:
        gene_name = clean_gene_name(column)
        if re.search(r"\(\d+\)$", str(column)) and gene_name not in gene_to_column:
            gene_to_column[gene_name] = column

    metadata_columns = [c for c in ["ModelID", "SequencingID", "ProfileID"] if c in header]
    selected_gene_columns = [gene_to_column[g] for g in gene_list if g in gene_to_column]
    missing_genes = [g for g in gene_list if g not in gene_to_column]

    print(f"    -> Training genes: {len(gene_list)}")
    print(f"    -> Matched CCLE genes: {len(selected_gene_columns)}")
    print(f"    -> Missing genes filled with zeros: {len(missing_genes)}")

    df_raw = pd.read_csv(
        CCLE_EXP_PATH,
        usecols=metadata_columns + selected_gene_columns,
        low_memory=False,
    )

    if "ModelID" in df_raw.columns:
        df_raw = df_raw.set_index("ModelID")
    elif "SequencingID" in df_raw.columns:
        df_raw = df_raw.set_index("SequencingID")
    elif "ProfileID" in df_raw.columns:
        df_raw = df_raw.set_index("ProfileID")
    else:
        raise RuntimeError("No usable CCLE expression identifier column found.")

    df_raw.index = df_raw.index.astype(str)
    df_raw = df_raw[~df_raw.index.duplicated(keep="first")]

    aligned_values = np.zeros((len(df_raw), len(gene_list)), dtype=np.float32)
    for gene_idx, gene in enumerate(gene_list):
        if gene in gene_to_column:
            aligned_values[:, gene_idx] = pd.to_numeric(
                df_raw[gene_to_column[gene]], errors="coerce"
            ).to_numpy(dtype=np.float32)

    aligned = pd.DataFrame(aligned_values, index=df_raw.index, columns=gene_list)
    if ARGS.expression_scaling == "historical_zscore":
        std = aligned.std(axis=0, ddof=0).replace(0, np.nan)
        aligned = (aligned - aligned.mean(axis=0)) / std
    aligned = aligned.fillna(0.0).astype(np.float32)
    return aligned, missing_genes


def prepare_response_table(graph_dict, expression_index):
    print("[*] Preparing CCLE/PRISM-style response labels...")
    df = pd.read_csv(CCLE_IC50_PATH, low_memory=False)
    df.columns = [c.lower() for c in df.columns]

    required = ["depmap_id", "name", "ic50"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required response columns: {missing}")

    df["ic50"] = pd.to_numeric(df["ic50"], errors="coerce")
    df = df[df["ic50"] > 0].copy()
    df["ln_ic50"] = np.log(df["ic50"])
    df = df.dropna(subset=["ln_ic50"])
    df = df[np.isfinite(df["ln_ic50"])]
    df = df[(df["ln_ic50"] > -15) & (df["ln_ic50"] < 15)].copy()

    min_val = df["ln_ic50"].min()
    max_val = df["ln_ic50"].max()
    df["norm_ln_ic50"] = (df["ln_ic50"] - min_val) / (max_val - min_val)
    df["normalization_ln_ic50_min"] = min_val
    df["normalization_ln_ic50_max"] = max_val

    name_to_key = {str(k).lower(): k for k in graph_dict.keys()}
    df["drug_lower"] = df["name"].astype(str).str.lower()
    df = df[df["drug_lower"].isin(name_to_key)].copy()
    df["drug_key"] = df["drug_lower"].map(name_to_key)
    df["depmap_id"] = df["depmap_id"].astype(str)
    df = df[df["depmap_id"].isin(expression_index)].copy()
    df = df.reset_index(drop=True)

    print(f"    -> Final external pairs: {len(df)}")
    print(f"    -> External cell lines: {df['depmap_id'].nunique()}")
    print(f"    -> Overlapping drugs: {df['drug_key'].nunique()}")
    return df


def build_coexpression_features(df_exp, coexp_dict):
    print("[*] Building CCLE co-expression features from aligned expression ranks...")
    exp_tensor = torch.tensor(df_exp.values, dtype=torch.float32)
    _, indices = torch.sort(exp_tensor, descending=True)
    features = {}

    for row_idx, cell_id in enumerate(df_exp.index):
        feature = torch.zeros(512, dtype=torch.float32)
        count = 0
        for gene_idx in indices[row_idx, :GENE_ADD_NUM].tolist():
            if int(gene_idx) in coexp_dict:
                feature += torch.tensor(coexp_dict[int(gene_idx)], dtype=torch.float32)
                count += 1
        if count > 0:
            feature = feature / count
        features[str(cell_id)] = feature

    return features


class CCLEDataset(Dataset):
    def __init__(self, df, graph_dict, molgnet_dict, df_exp, coexp_features):
        self.df = df.reset_index(drop=True)
        self.graph_dict = graph_dict
        self.molgnet_dict = molgnet_dict
        self.df_exp = df_exp
        self.coexp_features = coexp_features

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        drug_key = row["drug_key"]
        cell_id = str(row["depmap_id"])
        graph = self.graph_dict[drug_key]

        return Data(
            x=self.molgnet_dict[drug_key],
            edge_index=graph.edge_index,
            edge_attr=graph.edge_attr,
            GEF=torch.tensor(self.df_exp.loc[cell_id].values, dtype=torch.float32).unsqueeze(0),
            CoExp_Ft=self.coexp_features[cell_id].unsqueeze(0),
            ic50=torch.tensor([float(row["norm_ln_ic50"])], dtype=torch.float32),
        )


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "PCC": pearsonr(y_true, y_pred)[0],
        "SCC": spearmanr(y_true, y_pred)[0],
        "R2": r2_score(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MSE": mean_squared_error(y_true, y_pred),
    }


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def load_reggan_fold(fold, standalone):
    name = f"Best_RegGAN_Standalone_Fold{fold}.pkl" if standalone else f"Best_RegGAN_Fold{fold}.pkl"
    path = os.path.join(REGGAN_RESULT_DIR, name)
    epoch, generator, encoder, gnn, metadata = joblib.load(path)
    return generator.to(DEVICE).eval(), encoder.to(DEVICE).eval(), gnn.to(DEVICE).eval(), metadata


def load_baseline_fold(fold):
    path = os.path.join(BASELINE_RESULT_DIR, f"Best_Model_Fold{fold}.pkl")
    epoch, model, encoder, _ = joblib.load(path)
    model = model.to(DEVICE).eval()
    encoder = encoder.to(DEVICE).eval()
    return model, encoder


def reconstruct_warmstart_fold(fold, gene_dim):
    # Exact accepted-main initialization order.  This is the fixed branch used
    # by historical blended inference; it is not the original GeneCoExp branch.
    setup_seed(ARGS.model_seed)
    encoder = Encoder(gene_dim).to(DEVICE)
    gnn = GNN(in_ch=768, out_ch=768).to(DEVICE)
    generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3).to(DEVICE)
    checkpoint = joblib.load(os.path.join(BASELINE_RESULT_DIR, f"Best_Model_Fold{fold}.pkl"))
    generator.load_state_dict(checkpoint[1].state_dict(), strict=True)
    encoder.load_state_dict(checkpoint[2].state_dict(), strict=True)
    return generator.eval(), encoder.eval(), gnn.eval()


def infer_fold(loader, fold, gene_dim):
    print(f"[*] External inference with fold {fold}...")
    adv_generator, adv_encoder, adv_gnn, _ = load_reggan_fold(fold, standalone=True)
    blend_generator, blend_encoder, blend_gnn, _ = load_reggan_fold(fold, standalone=False)
    base_model, base_encoder = load_baseline_fold(fold)
    warm_generator, warm_encoder, warm_gnn = reconstruct_warmstart_fold(fold, gene_dim)

    adversarial_preds, blended_preds, baseline_preds, y_true = [], [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch = batch.to(DEVICE)

            gene_adv = adv_encoder(batch.GEF)
            drug_adv = adv_gnn(batch.x, batch.edge_index, batch.batch)
            pred_adv, _ = adv_generator(drug_adv, batch, gene_adv, batch.CoExp_Ft)

            gene_blend = blend_encoder(batch.GEF)
            drug_blend = blend_gnn(batch.x, batch.edge_index, batch.batch)
            pred_at_blend_selection, _ = blend_generator(
                drug_blend, batch, gene_blend, batch.CoExp_Ft
            )

            gene_warm = warm_encoder(batch.GEF)
            drug_warm = warm_gnn(batch.x, batch.edge_index, batch.batch)
            pred_warm, _ = warm_generator(drug_warm, batch, gene_warm, batch.CoExp_Ft)
            pred_blended = 0.5 * (pred_at_blend_selection + pred_warm)

            gene_base = base_encoder(batch.GEF)
            pred_base = base_model(batch.x, batch, gene_base, batch.CoExp_Ft)

            adversarial_preds.extend(pred_adv.view(-1).detach().cpu().numpy().tolist())
            blended_preds.extend(pred_blended.view(-1).detach().cpu().numpy().tolist())
            baseline_preds.extend(pred_base.view(-1).detach().cpu().numpy().tolist())
            y_true.extend(batch.ic50.view(-1).detach().cpu().numpy().tolist())

            if batch_idx % 50 == 0:
                print(f"    -> Fold {fold}: batch {batch_idx}/{len(loader)}", end="\r")

    print("")
    return (
        np.asarray(y_true),
        np.asarray(adversarial_preds),
        np.asarray(blended_preds),
        np.asarray(baseline_preds),
    )


def plot_density(y_true, y_pred, metrics, out_path):
    xy = np.vstack([y_true, y_pred])
    density = gaussian_kde(xy)(xy)
    order = density.argsort()
    x_plot, y_plot, z_plot = y_true[order], y_pred[order], density[order]

    fig = plt.figure(figsize=(8, 8))
    gs = gridspec.GridSpec(4, 4, wspace=0.1, hspace=0.1)
    ax_main = fig.add_subplot(gs[1:4, 0:3])
    ax_hist_x = fig.add_subplot(gs[0, 0:3], sharex=ax_main)
    ax_hist_y = fig.add_subplot(gs[1:4, 3], sharey=ax_main)

    ax_main.scatter(x_plot, y_plot, c=z_plot, s=8, cmap="RdYlBu_r", alpha=0.75, edgecolor="none")
    ax_main.plot([0, 1], [0, 1], color="#404040", linestyle="--", linewidth=2.0, label="Identity")
    ax_main.set_xlabel("Measured normalized ln(IC50) in CCLE/PRISM", fontsize=12, fontweight="bold")
    ax_main.set_ylabel("Predicted normalized ln(IC50)", fontsize=12, fontweight="bold")
    ax_main.grid(True, linestyle=":", alpha=0.6)

    ax_hist_x.hist(y_true, bins=50, color="#8da0cb", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax_hist_x.tick_params(axis="x", labelbottom=False)
    ax_hist_x.spines["top"].set_visible(False)
    ax_hist_x.spines["right"].set_visible(False)

    ax_hist_y.hist(y_pred, bins=50, color="#fc8d62", alpha=0.85, edgecolor="white", linewidth=0.3, orientation="horizontal")
    ax_hist_y.tick_params(axis="y", labelleft=False)
    ax_hist_y.spines["top"].set_visible(False)
    ax_hist_y.spines["right"].set_visible(False)

    text = "\n".join(
        [
            rf"$N={len(y_true):,}$",
            rf"$\mathrm{{PCC}}={metrics['PCC']:.4f}$",
            rf"$\mathrm{{SCC}}={metrics['SCC']:.4f}$",
        ]
    )
    ax_main.text(
        0.05,
        0.95,
        text,
        transform=ax_main.transAxes,
        fontsize=12,
        va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", alpha=0.92, edgecolor="gray"),
    )
    ax_main.legend(loc="lower right", fontsize=10)
    fig.suptitle("Zero-shot external validation: GDSC to CCLE/PRISM", fontsize=14, fontweight="bold", y=0.96)
    plt.savefig(out_path, dpi=300, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 88)
    print("CCLE/PRISM EXTERNAL VALIDATION WITH ALIGNED GENES AND 5-FOLD ENSEMBLE")
    print("=" * 88)
    print(f"[*] Device: {DEVICE}")
    print(f"[*] Output directory: {OUT_DIR}")
    print(f"[*] Expression scaling: {ARGS.expression_scaling}")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    for fold in range(5):
        for path in (
            os.path.join(BASELINE_RESULT_DIR, f"Best_Model_Fold{fold}.pkl"),
            os.path.join(REGGAN_RESULT_DIR, f"Best_RegGAN_Fold{fold}.pkl"),
            os.path.join(REGGAN_RESULT_DIR, f"Best_RegGAN_Standalone_Fold{fold}.pkl"),
        ):
            if not os.path.isfile(path) or os.path.getsize(path) < 1_000_000:
                raise FileNotFoundError(f"Missing or implausibly small checkpoint: {path}")

    gene_list = load_gene_list()
    graph_dict = joblib.load(GRAPH_DICT_PATH)
    molgnet_dict = joblib.load(MOLGNET_DICT_PATH)
    coexp_dict = joblib.load(GENECOEXP_DICT_PATH)

    df_exp, missing_genes = build_expression_matrix(gene_list)
    df_valid = prepare_response_table(graph_dict, set(df_exp.index))
    observed_counts = (
        len(df_valid), df_valid["depmap_id"].nunique(), df_valid["drug_key"].nunique()
    )
    expected_counts = (ARGS.expected_pairs, ARGS.expected_cells, ARGS.expected_drugs)
    if observed_counts != expected_counts:
        raise RuntimeError(
            f"CCLE cohort mismatch: observed pairs/cells/drugs={observed_counts}, expected={expected_counts}"
        )
    coexp_features = build_coexpression_features(df_exp, coexp_dict)

    dataset = CCLEDataset(df_valid, graph_dict, molgnet_dict, df_exp, coexp_features)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    fold_adversarial_preds = []
    fold_blended_preds = []
    fold_baseline_preds = []
    y_ref = None
    fold_rows = []

    for fold in range(5):
        y_true, adversarial_pred, blended_pred, baseline_pred = infer_fold(
            loader, fold, len(gene_list)
        )
        if y_ref is None:
            y_ref = y_true
        fold_adversarial_preds.append(adversarial_pred)
        fold_blended_preds.append(blended_pred)
        fold_baseline_preds.append(baseline_pred)

        for model_name, pred in [
            (f"GeneCoExp_Fold{fold}", baseline_pred),
            (f"AdversarialPredictor_Fold{fold}", adversarial_pred),
            (f"BlendedInference_Fold{fold}", blended_pred),
        ]:
            row = {"Model": model_name, "Fold": fold}
            row.update(compute_metrics(y_true, pred))
            fold_rows.append(row)

    adversarial_ens = np.mean(np.vstack(fold_adversarial_preds), axis=0)
    blended_ens = np.mean(np.vstack(fold_blended_preds), axis=0)
    baseline_ens = np.mean(np.vstack(fold_baseline_preds), axis=0)

    summary_rows = []
    for model_name, pred in [
        ("GeneCoExp_5FoldMean", baseline_ens),
        ("AdversarialPredictor_5FoldMean", adversarial_ens),
        ("BlendedInference_5FoldMean", blended_ens),
    ]:
        row = {"Model": model_name, "Fold": "Average"}
        row.update(compute_metrics(y_ref, pred))
        summary_rows.append(row)

    df_summary = pd.DataFrame(fold_rows + summary_rows)
    summary_path = os.path.join(OUT_DIR, "CCLE_Aligned_5Fold_Summary.csv")
    df_summary.to_csv(summary_path, index=False)

    pred_df = df_valid[["depmap_id", "name", "drug_key", "ln_ic50", "norm_ln_ic50"]].copy()
    pred_df["Pred_GeneCoExp_5FoldMean"] = baseline_ens
    pred_df["Pred_AdversarialPredictor_5FoldMean"] = adversarial_ens
    pred_df["Pred_BlendedInference_5FoldMean"] = blended_ens
    pred_path = os.path.join(OUT_DIR, "CCLE_Aligned_5Fold_Predictions.csv")
    pred_df.to_csv(pred_path, index=False)

    metadata_path = os.path.join(OUT_DIR, "CCLE_Aligned_Metadata.txt")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        handle.write(f"External pairs: {len(df_valid)}\n")
        handle.write(f"External cells: {df_valid['depmap_id'].nunique()}\n")
        handle.write(f"Overlapping drugs: {df_valid['drug_key'].nunique()}\n")
        handle.write(f"Training genes: {len(gene_list)}\n")
        handle.write(f"Matched CCLE genes: {len(gene_list) - len(missing_genes)}\n")
        handle.write(f"Missing genes filled with zero: {len(missing_genes)}\n")
        handle.write(f"Expression scaling: {ARGS.expression_scaling}\n")
        handle.write(f"Main result directory: {REGGAN_RESULT_DIR}\n")
        handle.write(f"Baseline directory: {BASELINE_RESULT_DIR}\n")
        handle.write(f"Response transform: ln(IC50), then cohort min-max for evaluation only\n")
        handle.write(
            f"Response normalization ln(IC50) minimum: "
            f"{df_valid['normalization_ln_ic50_min'].iloc[0]}\n"
        )
        handle.write(
            f"Response normalization ln(IC50) maximum: "
            f"{df_valid['normalization_ln_ic50_max'].iloc[0]}\n"
        )

    # The manuscript figure explicitly represents the standalone adversarial
    # predictor, not blended inference.
    best_metrics = compute_metrics(y_ref, adversarial_ens)
    figure_path = os.path.join(OUT_DIR, "CCLE_Aligned_5Fold_DensityScatter.pdf")
    plot_density(y_ref, adversarial_ens, best_metrics, figure_path)

    print("\n" + "=" * 60)
    print("FINAL EXTERNAL VALIDATION SUMMARY")
    print("=" * 60)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("-" * 60)
    print(f"[*] Summary saved to: {summary_path}")
    print(f"[*] Predictions saved to: {pred_path}")
    print(f"[*] Figure saved to: {figure_path}")
    print(f"[*] Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
