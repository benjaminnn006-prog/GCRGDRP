from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "Results" / "PerformanceGain_Stability"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COMPARATIVE = ROOT / "Comparative_5Fold_Stats.csv"
RUNS = (
    ROOT
    / "Results"
    / "Run_5Fold_RegGAN_Optimized_20260119_094017"
    / "5Fold_RegGAN_Optimized_Summary_WithErrorMetrics.csv"
)


def save_all(fig, name):
    for ext in ("pdf", "png", "svg"):
        target = ROOT / f"{name}.{ext}"
        fig.savefig(target, bbox_inches="tight", dpi=450)
    plt.close(fig)


def main():
    stats = pd.read_csv(COMPARATIVE)
    runs = pd.read_csv(RUNS)
    runs = runs[runs["Fold"].astype(str) != "Average"].copy()
    runs["Fold"] = runs["Fold"].astype(int) + 1

    model_name = "RegGAN-ResGNN"
    baselines = stats[stats["Model"] != model_name].copy()
    ours = stats[stats["Model"] == model_name].iloc[0]

    best_pcc = baselines.loc[baselines["PCC_mean"].idxmax()]
    best_r2 = baselines.loc[baselines["R2_mean"].idxmax()]
    best_rmse = baselines.loc[baselines["RMSE_mean"].idxmin()]
    best_mse = baselines.loc[baselines["MSE_mean"].idxmin()]

    gains = pd.DataFrame(
        {
            "Metric": ["PCC", r"$R^2$", "RMSE", "MSE"],
            "Improvement": [
                (ours["PCC_mean"] - best_pcc["PCC_mean"]) / best_pcc["PCC_mean"] * 100,
                (ours["R2_mean"] - best_r2["R2_mean"]) / best_r2["R2_mean"] * 100,
                (best_rmse["RMSE_mean"] - ours["RMSE_mean"]) / best_rmse["RMSE_mean"] * 100,
                (best_mse["MSE_mean"] - ours["MSE_mean"]) / best_mse["MSE_mean"] * 100,
            ],
            "Reference": [
                best_pcc["Model"],
                best_r2["Model"],
                best_rmse["Model"],
                best_mse["Model"],
            ],
        }
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(7.6, 3.35))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.42], wspace=0.50)
    ax0 = fig.add_subplot(grid[0, 0])
    stability_grid = grid[0, 1].subgridspec(2, 1, hspace=0.10)
    ax1 = fig.add_subplot(stability_grid[0, 0])
    ax1b = fig.add_subplot(stability_grid[1, 0], sharex=ax1)

    colors = ["#1f6b4a", "#47739d", "#b24c3d", "#d28a30"]
    y = np.arange(len(gains))
    bars = ax0.barh(y, gains["Improvement"], color=colors, edgecolor="#333333", linewidth=0.55)
    ax0.set_yticks(y)
    ax0.set_yticklabels(gains["Metric"])
    ax0.invert_yaxis()
    ax0.set_xlabel("Improvement over best baseline (%)")
    ax0.set_title("A  Relative performance gain", loc="left", fontweight="bold")
    ax0.grid(axis="x", color="#e6e6e6", linewidth=0.55)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.set_xlim(0, max(gains["Improvement"]) * 1.52)
    for bar, value, ref in zip(bars, gains["Improvement"], gains["Reference"]):
        ax0.text(
            value + max(gains["Improvement"]) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}% vs {ref}",
            va="center",
            ha="left",
            fontsize=7.2,
        )

    fold_x = runs["Fold"].to_numpy()
    ax1.plot(
        fold_x,
        runs["Test_PCC"],
        marker="o",
        markersize=4.2,
        linewidth=1.65,
        color="#1f6b4a",
    )
    ax1b.plot(
        fold_x,
        runs["Test_RMSE"],
        marker="s",
        markersize=3.9,
        linewidth=1.45,
        color="#b24c3d",
    )
    ax1.axhline(runs["Test_PCC"].mean(), color="#1f6b4a", linestyle="--", linewidth=0.85)
    ax1b.axhline(runs["Test_RMSE"].mean(), color="#b24c3d", linestyle="--", linewidth=0.85)
    ax1.set_xticks(fold_x)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1b.set_xticks(fold_x)
    ax1b.set_xlabel("Validation-selected run")
    ax1.set_ylabel("PCC", color="#1f6b4a", labelpad=6)
    ax1b.set_ylabel("RMSE", color="#b24c3d", labelpad=6)
    ax1.tick_params(axis="y", colors="#1f6b4a")
    ax1b.tick_params(axis="y", colors="#b24c3d")
    ax1.set_title("B  Run-to-run stability", loc="left", fontweight="bold")
    ax1.grid(axis="y", color="#e6e6e6", linewidth=0.55)
    ax1b.grid(axis="y", color="#e6e6e6", linewidth=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_visible(False)

    fig.subplots_adjust(top=0.88, bottom=0.18, left=0.09, right=0.97)

    output_name = "Figure_PerformanceGain_Stability_Revised"
    save_all(fig, output_name)

    gains.to_csv(ROOT / "PerformanceGain_ReferenceValues_Revised.csv", index=False)
    print(f"Saved {output_name} to {ROOT}")
    print(gains.to_string(index=False))


if __name__ == "__main__":
    main()
