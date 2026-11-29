import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "Results", "ComponentContribution_Profile")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    full_pcc = 0.9331
    full_r2 = 0.8704

    rows = [
        {
            "Variant": "NoGene",
            "Ablated component": "Cellular representations",
            "PCC": 0.8145,
            "R2": 0.6442,
        },
        {
            "Variant": "NoCoExp",
            "Ablated component": "Co-expression prior",
            "PCC": 0.9072,
            "R2": 0.8107,
        },
        {
            "Variant": "NoGAN",
            "Ablated component": "Adversarial regularization",
            "PCC": 0.9266,
            "R2": 0.8581,
        },
        {
            "Variant": "NoRes",
            "Ablated component": "Residual graph refinement",
            "PCC": 0.9301,
            "R2": 0.8639,
        },
    ]

    df = pd.DataFrame(rows)
    df["PCC decrease"] = full_pcc - df["PCC"]
    df["R2 decrease"] = full_r2 - df["R2"]
    df = df.sort_values("PCC decrease", ascending=True).reset_index(drop=True)
    df.to_csv(os.path.join(OUT_DIR, "ComponentContribution_Profile.csv"), index=False)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    colors = {
        "Cellular representations": "#256D85",
        "Co-expression prior": "#3FA7A3",
        "Adversarial regularization": "#D98C3A",
        "Residual graph refinement": "#E3B04B",
    }
    bar_colors = [colors[c] for c in df["Ablated component"]]
    labels = [f"{v}\n({c})" for v, c in zip(df["Variant"], df["Ablated component"])]
    y = np.arange(len(df))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.25), sharey=True)

    for ax, metric, title, xmax in [
        (axes[0], "PCC decrease", "PCC loss after ablation", 0.13),
        (axes[1], "R2 decrease", r"$R^2$ loss after ablation", 0.24),
    ]:
        vals = df[metric].values
        ax.barh(y, vals, color=bar_colors, edgecolor="#333333", linewidth=0.6, height=0.58)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=9)
        ax.set_xlabel("Absolute performance decrease", fontsize=10.5)
        ax.set_xlim(0, xmax)
        ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.28)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=9.5)

        for yi, val in zip(y, vals):
            offset = 0.003 if metric == "PCC decrease" else 0.005
            ax.text(
                val + offset,
                yi,
                f"{val:.4f}",
                va="center",
                ha="left",
                fontsize=9.2,
                color="#222222",
            )

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.8)
    axes[0].text(
        -0.17,
        1.05,
        "A",
        transform=axes[0].transAxes,
        fontsize=15,
        fontweight="bold",
        va="top",
        ha="left",
    )
    axes[1].text(
        -0.08,
        1.05,
        "B",
        transform=axes[1].transAxes,
        fontsize=15,
        fontweight="bold",
        va="top",
        ha="left",
    )

    plt.tight_layout(rect=[0.02, 0.02, 1.0, 1.0])

    for ext in ["pdf", "png", "svg"]:
        out_path = os.path.join(OUT_DIR, f"Figure_ComponentContribution_Profile.{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"saved: {out_path}")

    # Copy a manuscript-ready file to the working directory for Overleaf upload.
    for ext in ["pdf", "png", "svg"]:
        src = os.path.join(OUT_DIR, f"Figure_ComponentContribution_Profile.{ext}")
        dst = os.path.join(BASE_DIR, f"Figure_ComponentContribution_Profile.{ext}")
        with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
            fdst.write(fsrc.read())
        print(f"copied: {dst}")

    plt.close(fig)


if __name__ == "__main__":
    main()
