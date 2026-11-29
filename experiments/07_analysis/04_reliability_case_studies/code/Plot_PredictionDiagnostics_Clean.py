from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "Results" / "DrugWise_Reliability" / "DrugWise_AlignedPredictions.csv"
OUTDIR = ROOT / "Results" / "Supplementary_PredictionDiagnostics"
OUTPUT_STEM = "Figure_GDSC_Ensemble_PredictionDiagnostics_Clean"


def make_quantile_table(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["Residual"] = work["Pred"] - work["Real"]
    work["AbsError"] = work["Residual"].abs()
    work["Response decile"] = pd.qcut(work["Real"], 10, labels=False, duplicates="drop") + 1

    rows = []
    for decile, group in work.groupby("Response decile", observed=True):
        y = group["Real"].to_numpy()
        pred = group["Pred"].to_numpy()
        residual = pred - y
        rows.append(
            {
                "Decile": int(decile),
                "Bias": residual.mean(),
                "MAE": np.mean(np.abs(residual)),
                "RMSE": np.sqrt(np.mean(residual**2)),
            }
        )
    return pd.DataFrame(rows)


def plot_prediction_diagnostics(df: pd.DataFrame, table: pd.DataFrame) -> None:
    y = df["Real"].to_numpy()
    pred = df["Pred"].to_numpy()
    residual = pred - y

    colors = ["#f8fbf8", "#dbead5", "#a7cfa7", "#5fa16f", "#23684b", "#12372a"]
    cmap = LinearSegmentedColormap.from_list("bio_density", colors)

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

    fig = plt.figure(figsize=(10.8, 3.4), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.25])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # Panel A: measured-versus-predicted density scatter.
    hb = ax0.hexbin(y, pred, gridsize=55, mincnt=1, cmap=cmap, linewidths=0.0)
    lo = min(y.min(), pred.min()) - 0.015
    hi = max(y.max(), pred.max()) + 0.015
    ax0.plot([lo, hi], [lo, hi], linestyle="--", color="#5a5a5a", linewidth=1.0)
    ax0.set_xlim(lo, hi)
    ax0.set_ylim(lo, hi)
    ax0.set_xlabel("Measured response")
    ax0.set_ylabel("Predicted response")
    ax0.set_title("A  Prediction agreement", loc="left", fontweight="bold")
    cbar = fig.colorbar(hb, ax=ax0, fraction=0.046, pad=0.02)
    cbar.set_label("Pair count", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # Panel B: residual distribution.
    ax1.hist(residual, bins=70, density=True, color="#6da67a", edgecolor="white", linewidth=0.25)
    ax1.axvline(0, linestyle="--", color="#4c4c4c", linewidth=1.0)
    ax1.axvline(residual.mean(), color="#b24c3d", linewidth=1.2)
    ax1.set_xlabel("Residual (predicted - measured)")
    ax1.set_ylabel("Density")
    ax1.set_title("B  Residual distribution", loc="left", fontweight="bold")

    # Panel C: absolute error and bias across measured-response deciles.
    x = table["Decile"].to_numpy()
    mae = table["MAE"].to_numpy()
    bias = table["Bias"].to_numpy()
    rmse = table["RMSE"].to_numpy()
    ax2.plot(x, mae, marker="o", color="#23684b", linewidth=1.8, label="MAE")
    ax2.plot(x, rmse, marker="s", color="#7a9a3d", linewidth=1.6, label="RMSE")
    ax2.axhline(0, linestyle="--", color="#7a7a7a", linewidth=0.9)
    ax2b = ax2.twinx()
    ax2b.plot(x, bias, marker="^", color="#b24c3d", linewidth=1.5, label="Bias")
    ax2.set_xlabel("Measured-response decile")
    ax2.set_ylabel("Absolute error")
    ax2b.set_ylabel("Bias")
    ax2.set_xticks(x)
    ax2.set_title("C  Error across response range", loc="left", fontweight="bold")
    lines, labels = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, frameon=False, loc="upper center", ncol=3, fontsize=8)

    for ext in ["pdf", "png", "svg"]:
        fig.savefig(OUTDIR / f"{OUTPUT_STEM}.{ext}", dpi=600, bbox_inches="tight")
        fig.savefig(ROOT / f"{OUTPUT_STEM}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT)
    required = {"Real", "Pred", "CellLine", "Drug"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    table = make_quantile_table(df)
    plot_prediction_diagnostics(df, table)

    print("Saved clean prediction diagnostics:")
    for ext in ["pdf", "png", "svg"]:
        print(ROOT / f"{OUTPUT_STEM}.{ext}")
        print(OUTDIR / f"{OUTPUT_STEM}.{ext}")


if __name__ == "__main__":
    main()
