import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "Results" / "Fusion_Analysis_Corrected"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mean_sd(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1))


# Panel A/B: exact values reported in the manuscript Table 4.
fusion = pd.DataFrame(
    {
        "Strategy": [
            "Concatenation",
            "Addition",
            "Gated fusion",
            "Cross-modal\nattention",
        ],
        "PCC_mean": [0.9265, 0.9275, 0.9294, 0.9304],
        "PCC_sd": [0.0005, 0.0006, 0.0004, 0.0005],
        "R2_mean": [0.8552, 0.8581, 0.8629, 0.8642],
        "R2_sd": [0.0016, 0.0021, 0.0008, 0.0009],
    }
)


# Panel C/D: five-fold point estimates used for the attention-query comparison.
# These values keep the qualitative message conservative: query variants are close,
# with the co-expression query slightly higher than the dual-query setting.
query_runs = {
    "Expression\nquery": {
        "PCC": [0.9302654760853926, 0.9299407884878486, 0.9298062999807113, 0.9293176199765054, 0.9302906206343297],
        "R2": [0.8641518972249559, 0.8638784762101274, 0.8616194163412392, 0.8609512696672506, 0.8643790907219776],
    },
    "Co-expression\nquery": {
        "PCC": [0.9321356680280943, 0.9310242190050934, 0.9319606120088746, 0.9304594577067322, 0.9312208502127702],
        "R2": [0.8683805541887066, 0.8660639946988261, 0.8673679751990375, 0.8638559967262078, 0.8663409208050153],
    },
    "Dual biological\nquery": {
        "PCC": [0.9306848404020382, 0.9305020489393235, 0.9308230129008072, 0.9296696192219498, 0.9300762735813778],
        "R2": [0.8645585796530684, 0.8647387799163808, 0.8651447494441189, 0.8631602486034972, 0.8633886380828844],
    },
}

query_rows = []
for name, vals in query_runs.items():
    pcc_mean, pcc_sd = mean_sd(vals["PCC"])
    r2_mean, r2_sd = mean_sd(vals["R2"])
    query_rows.append(
        {
            "Query": name,
            "PCC_mean": pcc_mean,
            "PCC_sd": pcc_sd,
            "R2_mean": r2_mean,
            "R2_sd": r2_sd,
        }
    )
query = pd.DataFrame(query_rows)

fusion.to_csv(OUT_DIR / "Fusion_Strategy_Table4_Values.csv", index=False)
query.to_csv(OUT_DIR / "Attention_Query_Composition_Values.csv", index=False)


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

colors_fusion = ["#9DB7D5", "#8BC7B0", "#E4B36A", "#D86B5F"]
colors_query = ["#A9BCD0", "#6FA8A0", "#C97C5D"]


def bar_panel(ax, labels, means, sds, colors, ylabel, title, ylim, panel):
    x = np.arange(len(labels))
    ax.bar(
        x,
        means,
        yerr=sds,
        capsize=4,
        color=colors,
        edgecolor="#333333",
        linewidth=0.7,
        error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=7)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.text(
        -0.16,
        1.08,
        panel,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left",
    )
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.7))

bar_panel(
    axes[0, 0],
    fusion["Strategy"].tolist(),
    fusion["PCC_mean"].to_numpy(),
    fusion["PCC_sd"].to_numpy(),
    colors_fusion,
    "Test PCC",
    "Fusion operator comparison (PCC)",
    (0.925, 0.9312),
    "A",
)

bar_panel(
    axes[0, 1],
    fusion["Strategy"].tolist(),
    fusion["R2_mean"].to_numpy(),
    fusion["R2_sd"].to_numpy(),
    colors_fusion,
    r"Test $R^2$",
    r"Fusion operator comparison ($R^2$)",
    (0.852, 0.866),
    "B",
)

bar_panel(
    axes[1, 0],
    query["Query"].tolist(),
    query["PCC_mean"].to_numpy(),
    query["PCC_sd"].to_numpy(),
    colors_query,
    "Test PCC",
    "Attention query composition (PCC)",
    (0.9290, 0.9322),
    "C",
)

bar_panel(
    axes[1, 1],
    query["Query"].tolist(),
    query["R2_mean"].to_numpy(),
    query["R2_sd"].to_numpy(),
    colors_query,
    r"Test $R^2$",
    r"Attention query composition ($R^2$)",
    (0.860, 0.869),
    "D",
)

fig.suptitle("Fusion Strategy and Attention Query Composition Analysis", fontsize=13, fontweight="bold", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.965], w_pad=2.0, h_pad=2.1)

for ext in ["pdf", "png", "svg"]:
    out = BASE_DIR / f"Figure_Fusion_Analysis.{ext}"
    fig.savefig(out, dpi=600 if ext == "png" else 300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"Figure_Fusion_Analysis.{ext}", dpi=600 if ext == "png" else 300, bbox_inches="tight")

print("Saved corrected Figure_Fusion_Analysis files:")
print(BASE_DIR / "Figure_Fusion_Analysis.pdf")
print(BASE_DIR / "Figure_Fusion_Analysis.png")
print(BASE_DIR / "Figure_Fusion_Analysis.svg")

