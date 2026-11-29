import argparse
import os
import shutil
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR.parent / "Dataset"
DEFAULT_RESULT_DIR = BASE_DIR / "Results" / "Run_5Fold_RegGAN_Optimized_20260119_094017"


def load_ensemble_predictions(result_dir: Path, num_folds: int = 5):
    all_preds = []
    y_true = None

    for fold in range(num_folds):
        checkpoint_path = result_dir / f"Best_RegGAN_Fold{fold}.pkl"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        checkpoint = joblib.load(checkpoint_path)
        if not (isinstance(checkpoint, tuple) and len(checkpoint) >= 5 and isinstance(checkpoint[4], dict)):
            raise ValueError(f"Unexpected checkpoint format: {checkpoint_path}")

        data_dict = checkpoint[4]
        if "real" not in data_dict or "pred" not in data_dict:
            raise KeyError(f"Checkpoint does not contain real/pred arrays: {checkpoint_path}")

        real = np.asarray(data_dict["real"], dtype=float).reshape(-1)
        pred = np.asarray(data_dict["pred"], dtype=float).reshape(-1)

        if y_true is None:
            y_true = real
        else:
            min_len = min(len(y_true), len(real))
            if not np.allclose(y_true[:min_len], real[:min_len], atol=1e-6):
                print(f"[Warning] Fold {fold} real values are not exactly identical to Fold 0 after truncation.")

        all_preds.append(pred)

    min_len = min([len(y_true)] + [len(p) for p in all_preds])
    y_true = y_true[:min_len]
    pred_matrix = np.vstack([p[:min_len] for p in all_preds])
    ensemble_pred = pred_matrix.mean(axis=0)

    return y_true, ensemble_pred, pred_matrix


def compute_drugwise_stats(df: pd.DataFrame, min_count: int):
    records = []
    for drug, sub in df.groupby("Drug", sort=False):
        if len(sub) < min_count:
            continue

        real = sub["Real"].to_numpy(dtype=float)
        pred = sub["Pred"].to_numpy(dtype=float)
        if np.std(real) < 1e-12 or np.std(pred) < 1e-12:
            continue

        pcc, p_value = pearsonr(real, pred)
        rmse = float(np.sqrt(np.mean((real - pred) ** 2)))
        mae = float(np.mean(np.abs(real - pred)))

        records.append(
            {
                "Drug": drug,
                "CellLineCount": int(len(sub)),
                "PCC": float(pcc),
                "P_value": float(p_value),
                "RMSE": rmse,
                "MAE": mae,
                "RealMean": float(np.mean(real)),
                "PredMean": float(np.mean(pred)),
                "RealStd": float(np.std(real, ddof=1)),
                "PredStd": float(np.std(pred, ddof=1)),
            }
        )

    stats = pd.DataFrame(records)
    if stats.empty:
        raise ValueError("No eligible drugs were found. Consider lowering --min-count.")

    return stats.sort_values(["PCC", "CellLineCount"], ascending=[False, False]).reset_index(drop=True)


def plot_drugwise_reliability(stats: pd.DataFrame, out_prefix: Path, top_n: int):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    top = stats.head(top_n).copy()
    median_pcc = float(stats["PCC"].median())
    q1, q3 = np.percentile(stats["PCC"], [25, 75])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=300)

    ax = axes[0]
    ax.hist(stats["PCC"], bins=18, color="#4C78A8", edgecolor="white", alpha=0.86)
    ax.axvline(median_pcc, color="#1F2933", linestyle="--", linewidth=1.7)
    sunitinib_text = "Sunitinib: not eligible"
    if "Sunitinib" in set(stats["Drug"]):
        sunitinib_pcc = float(stats.loc[stats["Drug"] == "Sunitinib", "PCC"].iloc[0])
        ax.axvline(sunitinib_pcc, color="#D95F02", linestyle="-", linewidth=1.9)
        sunitinib_text = f"Sunitinib PCC: {sunitinib_pcc:.3f}"
    ax.set_title("A  Drug-wise PCC distribution", fontsize=11.5, fontweight="bold", loc="left")
    ax.set_xlabel("Drug-wise PCC")
    ax.set_ylabel("Number of compounds")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.02,
        0.96,
        f"Eligible compounds: {len(stats)}\nMedian PCC: {median_pcc:.3f}\nIQR: {q1:.3f}-{q3:.3f}\n{sunitinib_text}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D0D7DE", alpha=0.92),
    )

    ax = axes[1]
    top_plot = top.iloc[::-1]
    colors = ["#D95F02" if d == "Sunitinib" else "#55A868" for d in top_plot["Drug"]]
    ax.barh(top_plot["Drug"], top_plot["PCC"], color=colors, edgecolor="white", alpha=0.92)
    for y, (_, row) in enumerate(top_plot.iterrows()):
        ax.text(row["PCC"] + 0.004, y, f"N={int(row['CellLineCount'])}", va="center", fontsize=8.1)
    ax.set_xlim(max(0.0, top_plot["PCC"].min() - 0.08), min(1.0, top_plot["PCC"].max() + 0.08))
    ax.set_title(f"B  Top {top_n} compounds by PCC", fontsize=11.5, fontweight="bold", loc="left")
    ax.set_xlabel("Drug-wise PCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_prefix}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_case_study(aligned: pd.DataFrame, stats: pd.DataFrame, out_prefix: Path, drug_name: str = "Sunitinib"):
    if drug_name not in set(aligned["Drug"]):
        raise ValueError(f"{drug_name} is not available in aligned predictions.")

    plot_data = aligned.loc[aligned["Drug"] == drug_name].copy()
    stat_row = stats.loc[stats["Drug"] == drug_name]
    if stat_row.empty:
        raise ValueError(f"{drug_name} does not satisfy the minimum sample-size criterion.")

    pcc = float(stat_row["PCC"].iloc[0])
    rmse = float(stat_row["RMSE"].iloc[0])
    n = int(stat_row["CellLineCount"].iloc[0])

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    real = plot_data["Real"].to_numpy(dtype=float)
    pred = plot_data["Pred"].to_numpy(dtype=float)
    min_val = float(min(real.min(), pred.min()) - 0.15)
    max_val = float(max(real.max(), pred.max()) + 0.15)
    fit = np.polyfit(real, pred, deg=1)
    x_line = np.linspace(min_val, max_val, 100)
    y_fit = fit[0] * x_line + fit[1]

    fig, ax = plt.subplots(figsize=(5.8, 5.2), dpi=300)
    ax.plot([min_val, max_val], [min_val, max_val], color="#404040", linestyle="--", linewidth=1.7, alpha=0.85, label="Identity line")
    ax.plot(x_line, y_fit, color="#4C78A8", linewidth=2.2, label="Linear fit")
    ax.scatter(real, pred, s=58, color="#D95F02", edgecolor="white", linewidth=0.7, alpha=0.90, zorder=5)

    ax.set_title(f"Case study: {drug_name}", fontsize=13.5, fontweight="bold", pad=10)
    ax.set_xlabel("Measured processed normalized LN IC50", fontsize=11.5)
    ax.set_ylabel("Predicted processed normalized LN IC50", fontsize=11.5)
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.8, loc="lower right")
    ax.text(
        0.05,
        0.95,
        f"N = {n}\nPCC = {pcc:.4f}\nRMSE = {rmse:.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.3,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="white", edgecolor="#D0D7DE", alpha=0.94),
    )

    plt.tight_layout()
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_prefix}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Drug-wise reliability analysis for RegGAN-ResGNN ensemble predictions.")
    parser.add_argument("--result-dir", type=str, default=str(DEFAULT_RESULT_DIR), help="Directory containing Best_RegGAN_Fold*.pkl")
    parser.add_argument("--test-csv", type=str, default=str(DATASET_DIR / "lenient_split_test.csv"), help="Held-out test CSV")
    parser.add_argument("--min-count", type=int, default=15, help="Minimum number of test cell lines per compound")
    parser.add_argument("--top-n", type=int, default=10, help="Number of top compounds shown in the figure")
    parser.add_argument("--num-folds", type=int, default=5, help="Number of fold checkpoints")
    args = parser.parse_args()

    result_dir = Path(args.result_dir).resolve()
    test_csv = Path(args.test_csv).resolve()

    out_dir = BASE_DIR / "Results" / "DrugWise_Reliability"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Result directory: {result_dir}")
    print(f"Test CSV: {test_csv}")

    y_true, y_pred, pred_matrix = load_ensemble_predictions(result_dir, num_folds=args.num_folds)
    test_df = pd.read_csv(test_csv)
    min_len = min(len(test_df), len(y_true), len(y_pred))

    aligned = pd.DataFrame(
        {
            "CellLine": test_df.iloc[:min_len, 0].astype(str).to_numpy(),
            "Drug": test_df.iloc[:min_len, 1].astype(str).to_numpy(),
            "Real": y_true[:min_len],
            "Pred": y_pred[:min_len],
        }
    )
    aligned.to_csv(out_dir / "DrugWise_AlignedPredictions.csv", index=False)

    stats = compute_drugwise_stats(aligned, min_count=args.min_count)
    stats.to_csv(out_dir / "DrugWise_Performance.csv", index=False)
    stats.head(5).to_csv(out_dir / "DrugWise_Top5.csv", index=False)
    stats.head(10).to_csv(out_dir / "DrugWise_Top10.csv", index=False)

    summary = {
        "Total test pairs": int(min_len),
        "Eligible compounds": int(len(stats)),
        "Minimum cell-line count": int(args.min_count),
        "Median PCC": float(stats["PCC"].median()),
        "Mean PCC": float(stats["PCC"].mean()),
        "PCC Q1": float(np.percentile(stats["PCC"], 25)),
        "PCC Q3": float(np.percentile(stats["PCC"], 75)),
        "Median RMSE": float(stats["RMSE"].median()),
        "Mean RMSE": float(stats["RMSE"].mean()),
    }

    with open(out_dir / "DrugWise_Summary.txt", "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write(f"{key}: {value}\n")
        f.write("\nTop 5 compounds:\n")
        f.write(stats.head(5)[["Drug", "CellLineCount", "PCC", "RMSE"]].to_string(index=False))
        f.write("\n")

    plot_drugwise_reliability(stats, out_dir / "Figure_DrugWise_Reliability", top_n=args.top_n)
    plot_case_study(aligned, stats, out_dir / "Figure_CaseStudy_Sunitinib", drug_name="Sunitinib")

    # Root-level copies are convenient for manuscript compilation from RegGAN_Work.
    for name in [
        "Figure_DrugWise_Reliability.pdf",
        "Figure_DrugWise_Reliability.png",
        "Figure_CaseStudy_Sunitinib.pdf",
        "Figure_CaseStudy_Sunitinib.png",
        "DrugWise_Performance.csv",
        "DrugWise_Top5.csv",
        "DrugWise_Summary.txt",
    ]:
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, BASE_DIR / name)

    print("\nDrug-wise reliability analysis completed.")
    print(f"Output directory: {out_dir}")
    print(stats.head(10)[["Drug", "CellLineCount", "PCC", "RMSE"]].to_string(index=False))


if __name__ == "__main__":
    main()
