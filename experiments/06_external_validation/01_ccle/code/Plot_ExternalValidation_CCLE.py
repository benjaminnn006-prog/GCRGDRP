from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "Results"


def find_latest_run() -> Path:
    runs = sorted(
        [p for p in RESULTS_DIR.iterdir() if p.is_dir() and p.name.startswith("Run_CCLE_Aligned_5Fold_")],
        key=lambda p: p.stat().st_mtime,
    )
    if not runs:
        raise FileNotFoundError("No Run_CCLE_Aligned_5Fold_* result directory found.")
    return runs[-1]


def set_style() -> None:
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    mpl.rcParams["font.size"] = 12
    mpl.rcParams["axes.linewidth"] = 1.2
    mpl.rcParams["xtick.major.width"] = 1.2
    mpl.rcParams["ytick.major.width"] = 1.2
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42


def load_inputs(run_dir: Path):
    summary_path = run_dir / "CCLE_Aligned_5Fold_Summary.csv"
    pred_path = run_dir / "CCLE_Aligned_5Fold_Predictions.csv"
    meta_path = run_dir / "CCLE_Aligned_Metadata.txt"

    if not summary_path.exists() or not pred_path.exists():
        raise FileNotFoundError(f"Missing summary/prediction files in {run_dir}")

    summary = pd.read_csv(summary_path)
    predictions = pd.read_csv(pred_path)

    metadata = {}
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                metadata[k.strip()] = v.strip()

    return summary, predictions, metadata


def get_reggan_metrics(summary: pd.DataFrame) -> pd.Series:
    row = summary[
        (summary["Model"] == "RegGAN_5FoldMean")
        & (summary["Fold"].astype(str) == "Average")
    ]
    if row.empty:
        raise RuntimeError("RegGAN_5FoldMean average row not found in summary CSV.")
    return row.iloc[0]


def style_axis(ax, grid_axis="both") -> None:
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.26, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_joint_figure(predictions: pd.DataFrame, metrics_row: pd.Series, metadata: dict, out_pdf: Path, out_png: Path) -> None:
    x = predictions["norm_ln_ic50"].to_numpy()
    y = predictions["Pred_RegGAN_5FoldMean"].to_numpy()

    set_style()

    fig = plt.figure(figsize=(8.8, 7.4), dpi=300)
    gs = fig.add_gridspec(
        4,
        4,
        left=0.10,
        right=0.95,
        bottom=0.10,
        top=0.90,
        hspace=0.05,
        wspace=0.05,
    )

    ax_histx = fig.add_subplot(gs[0, 0:3])
    ax_main = fig.add_subplot(gs[1:4, 0:3], sharex=ax_histx)
    ax_histy = fig.add_subplot(gs[1:4, 3], sharey=ax_main)

    hb = ax_main.hexbin(
        x,
        y,
        gridsize=95,
        cmap="YlOrRd",
        bins="log",
        mincnt=1,
        linewidths=0.0,
    )

    low = min(float(np.nanmin(x)), float(np.nanmin(y)), 0.0)
    high = max(float(np.nanmax(x)), float(np.nanmax(y)), 1.0)
    ax_main.plot([low, high], [low, high], linestyle="--", color="#4D4D4D", linewidth=2.0, alpha=0.9)

    ax_main.set_xlabel("Measured processed normalized LN IC50", fontweight="bold")
    ax_main.set_ylabel("Predicted processed normalized LN IC50", fontweight="bold")
    style_axis(ax_main, grid_axis="both")

    bins = np.linspace(0, 1, 45)
    ax_histx.hist(x, bins=bins, color="#4E79A7", alpha=0.85, edgecolor="white", linewidth=0.4)
    ax_histx.set_ylabel("Count", fontweight="bold")
    ax_histx.tick_params(axis="x", labelbottom=False)
    ax_histx.grid(axis="y", linestyle="--", alpha=0.20, linewidth=0.8)
    ax_histx.spines["top"].set_visible(False)
    ax_histx.spines["right"].set_visible(False)

    ax_histy.hist(y, bins=bins, color="#E15759", alpha=0.85, edgecolor="white", linewidth=0.4, orientation="horizontal")
    ax_histy.set_xlabel("Count", fontweight="bold")
    ax_histy.tick_params(axis="y", labelleft=False)
    ax_histy.grid(axis="x", linestyle="--", alpha=0.20, linewidth=0.8)
    ax_histy.spines["top"].set_visible(False)
    ax_histy.spines["right"].set_visible(False)

    n_pairs = metadata.get("External pairs", f"{len(predictions)}")
    n_cells = metadata.get("External cells", "NA")
    n_drugs = metadata.get("Overlapping drugs", "NA")
    textbox = "\n".join(
        [
            f"N pairs = {n_pairs}",
            f"Cell lines = {n_cells}",
            f"Drugs = {n_drugs}",
            f"PCC = {float(metrics_row['PCC']):.4f}",
            f"SCC = {float(metrics_row['SCC']):.4f}",
        ]
    )
    ax_main.text(
        0.03,
        0.97,
        textbox,
        transform=ax_main.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#8A8A8A", alpha=0.94),
    )

    cbar = fig.colorbar(hb, ax=ax_main, fraction=0.046, pad=0.02)
    cbar.set_label("log density", fontsize=11)

    fig.suptitle(
        "Zero-shot external validation from GDSC to the aligned CCLE-derived cohort",
        fontsize=15,
        fontweight="bold",
        y=0.965,
    )

    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    run_dir = find_latest_run()
    summary, predictions, metadata = load_inputs(run_dir)
    reggan_metrics = get_reggan_metrics(summary)

    out_pdf = BASE_DIR / "Figure_ExternalValidation_CCLE.pdf"
    out_png = BASE_DIR / "Figure_ExternalValidation_CCLE.png"

    make_joint_figure(predictions, reggan_metrics, metadata, out_pdf, out_png)

    print("=" * 78)
    print("EXTERNAL VALIDATION FIGURE GENERATED")
    print("=" * 78)
    print(
        f"RegGAN external metrics | PCC = {float(reggan_metrics['PCC']):.4f} | "
        f"SCC = {float(reggan_metrics['SCC']):.4f}"
    )
    print("-" * 78)
    print(f"[OK] PDF saved to: {out_pdf}")
    print(f"[OK] PNG saved to: {out_png}")


if __name__ == "__main__":
    main()
