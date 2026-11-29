from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "Results" / "DrugWise_Reliability" / "DrugWise_AlignedPredictions.csv"
OUTDIR = ROOT / "Results" / "EntityWise_Reliability"
MIN_CELL_PAIRS = 15
TOP_COMPOUNDS = ["Sunitinib", "Belinostat", "QL-X-138", "S-Trityl-L-cysteine"]


def safe_pcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or len(np.unique(y_true)) < 2 or len(np.unique(y_pred)) < 2:
        return np.nan
    return float(pearsonr(y_true, y_pred).statistic)


def compute_group_metrics(df: pd.DataFrame, group_col: str, min_pairs: int) -> pd.DataFrame:
    rows = []
    for name, group in df.groupby(group_col):
        if len(group) < min_pairs:
            continue
        y = group["Real"].to_numpy()
        pred = group["Pred"].to_numpy()
        residual = pred - y
        rows.append(
            {
                group_col: name,
                "N": int(len(group)),
                "PCC": safe_pcc(y, pred),
                "RMSE": float(np.sqrt(np.mean(residual**2))),
                "MAE": float(np.mean(np.abs(residual))),
                "Bias": float(np.mean(residual)),
            }
        )
    return pd.DataFrame(rows).sort_values("PCC", ascending=False)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(OUTDIR / f"{stem}.{ext}", dpi=600, bbox_inches="tight")
        fig.savefig(ROOT / f"{stem}.{ext}", dpi=600, bbox_inches="tight")


def plot_cell_line_reliability(metrics: pd.DataFrame) -> None:
    green = "#23684b"
    light_green = "#8fbc8f"
    olive = "#7a9a3d"
    red = "#b24c3d"

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.1), constrained_layout=True)

    panels = [
        ("A  Cell-line PCC", "PCC", green, "Pearson correlation"),
        ("B  Cell-line RMSE", "RMSE", olive, "RMSE"),
        ("C  Cell-line bias", "Bias", red, "Bias"),
    ]
    for ax, (title, col, color, xlabel) in zip(axes, panels):
        values = metrics[col].dropna().to_numpy()
        ax.hist(values, bins=34, color=color, alpha=0.78, edgecolor="white", linewidth=0.35)
        median = float(np.median(values))
        ax.axvline(median, linestyle="--", color="#4f4f4f", linewidth=0.9, alpha=0.75)
        if col == "Bias":
            ax.axvline(0, linestyle=":", color="#6f6f6f", linewidth=0.9, alpha=0.75)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Cell-line count")

    save_figure(fig, "Figure_CellLineWise_Reliability")
    plt.close(fig)


def plot_top_compounds(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.0), constrained_layout=True)
    axes = axes.ravel()
    point_color = "#2f7f5f"
    line_color = "#4f4f4f"
    fit_color = "#b24c3d"

    for idx, (ax, drug) in enumerate(zip(axes, TOP_COMPOUNDS), start=1):
        group = df[df["Drug"] == drug].copy()
        y = group["Real"].to_numpy()
        pred = group["Pred"].to_numpy()
        pcc = safe_pcc(y, pred)
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        lo = min(y.min(), pred.min()) - 0.02
        hi = max(y.max(), pred.max()) + 0.02

        ax.scatter(y, pred, s=28, alpha=0.75, color=point_color, edgecolor="white", linewidth=0.35)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color=line_color, linewidth=1.0)
        if len(group) >= 2:
            coef = np.polyfit(y, pred, 1)
            xs = np.linspace(lo, hi, 100)
            ax.plot(xs, coef[0] * xs + coef[1], color=fit_color, linewidth=1.2, alpha=0.85)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        panel = chr(ord("A") + idx - 1)
        ax.set_title(f"{panel}  {drug}", loc="left", fontweight="bold")
        ax.set_xlabel("Measured response")
        ax.set_ylabel("Predicted response")
        ax.text(
            0.04,
            0.94,
            f"PCC = {pcc:.4f}\nRMSE = {rmse:.4f}\nN = {len(group)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#d0d0d0", alpha=0.9),
        )

    save_figure(fig, "Figure_TopCompound_CaseStudies")
    plt.close(fig)


def main() -> None:
    setup_style()
    df = pd.read_csv(INPUT)
    required = {"CellLine", "Drug", "Real", "Pred"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    cell_metrics = compute_group_metrics(df, "CellLine", MIN_CELL_PAIRS)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cell_metrics.to_csv(OUTDIR / "CellLineWise_Performance.csv", index=False)
    plot_cell_line_reliability(cell_metrics)
    plot_top_compounds(df)

    summary = {
        "eligible_cell_lines": len(cell_metrics),
        "min_pairs_per_cell_line": MIN_CELL_PAIRS,
        "median_cell_line_pcc": float(cell_metrics["PCC"].median()),
        "median_cell_line_rmse": float(cell_metrics["RMSE"].median()),
        "median_cell_line_bias": float(cell_metrics["Bias"].median()),
    }
    pd.DataFrame([summary]).to_csv(OUTDIR / "CellLineWise_Summary.csv", index=False)
    print(pd.DataFrame([summary]).round(6).to_string(index=False))
    print("Saved figures to:")
    for stem in ["Figure_CellLineWise_Reliability", "Figure_TopCompound_CaseStudies"]:
        print(ROOT / f"{stem}.pdf")
        print(OUTDIR / f"{stem}.pdf")


if __name__ == "__main__":
    main()
