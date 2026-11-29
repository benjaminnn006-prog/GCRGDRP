#!/usr/bin/env python3
"""Validate and aggregate the corrected four-mode GCMG-DRP ablations."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ABLATION_ROOT = PROJECT_ROOT / "experiments" / "03_ablations"
MODE_CONFIG = {
    "no_gene": ("01_no_gene", "NoGene"),
    "no_coexp": ("02_no_coexpression", "NoCoExp"),
    "no_gan": ("03_no_adversarial", "NoGAN"),
    "no_res": ("04_no_residual_gcn", "NoRes"),
}
METRICS = ("PCC", "R2", "RMSE", "MSE")


def normalized_run_id(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not token:
        raise ValueError("run ID must contain at least one letter or number")
    return token


def load_main_reference(main_result_dir: Path):
    path = main_result_dir / "5Fold_RegGAN_Optimized_Summary.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing accepted main summary: {path}")
    frame = pd.read_csv(path)
    if "Fold" not in frame.columns:
        raise ValueError(f"Main summary has no Fold column: {path}")
    average = frame.loc[frame["Fold"].astype(str) == "Average"]
    if len(average) != 1:
        numeric = frame[pd.to_numeric(frame["Fold"], errors="coerce").notna()]
        if len(numeric) != 5:
            raise ValueError(f"Cannot determine main five-fold mean: {path}")
        main = numeric.mean(numeric_only=True)
    else:
        main = average.iloc[0]

    rows = []
    for inference, prefix in (("standalone", "Adversarial"), ("blended", "Blended")):
        row = {"Model": "Full", "Inference_Mode": inference}
        for metric in METRICS:
            column = f"{prefix}_Test_{metric}"
            if column not in main.index:
                raise ValueError(f"Missing main metric {column} in {path}")
            row[metric] = float(main[column])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--main-result-dir", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    run_id = normalized_run_id(args.run_id)
    folds = sorted(set(args.folds))
    if not folds or any(fold not in range(5) for fold in folds):
        raise ValueError("--folds must be a non-empty subset of 0..4")

    comparison_rows = load_main_reference(Path(args.main_result_dir).resolve())
    main_by_inference = {
        row["Inference_Mode"]: row for row in comparison_rows if row["Model"] == "Full"
    }

    for mode, (experiment, label) in MODE_CONFIG.items():
        run_dir = (
            ABLATION_ROOT
            / experiment
            / "results"
            / f"Run_{label}_Corrected_{run_id}"
        )
        rows = []
        for fold in folds:
            summary_path = run_dir / f"Fold{fold}_Summary.csv"
            standalone_path = run_dir / f"Best_{label}_Standalone_Fold{fold}.pkl"
            blended_path = run_dir / f"Best_{label}_Blended_Fold{fold}.pkl"
            if not summary_path.is_file():
                raise FileNotFoundError(f"Missing fold summary: {summary_path}")
            for checkpoint in (standalone_path, blended_path):
                if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000:
                    raise FileNotFoundError(
                        f"Missing or implausibly small checkpoint: {checkpoint}"
                    )

            frame = pd.read_csv(summary_path)
            if len(frame) != 1 or int(frame.iloc[0]["Fold"]) != fold:
                raise ValueError(f"Invalid fold summary: {summary_path}")
            if str(frame.iloc[0]["Mode"]) != mode:
                raise ValueError(f"Mode mismatch in {summary_path}")
            required = [
                f"{inference}_Test_{metric}"
                for inference in ("Standalone", "Blended")
                for metric in METRICS
            ]
            missing = [column for column in required if column not in frame.columns]
            if missing:
                raise ValueError(f"Missing columns in {summary_path}: {missing}")
            if frame[required].isna().any().any():
                raise ValueError(f"NaN metric in {summary_path}")
            rows.append(frame)

        fold_frame = pd.concat(rows, ignore_index=True).sort_values("Fold")
        metric_columns = [
            column
            for column in fold_frame.columns
            if column.startswith(("FixedWarmStart_", "Standalone_", "Blended_"))
            and column.endswith(("PCC", "R2", "RMSE", "MSE"))
        ]
        summary = fold_frame[["Fold", "Mode", *metric_columns]].copy()
        average = {
            "Fold": "Average",
            "Mode": mode,
            **{column: fold_frame[column].mean() for column in metric_columns},
        }
        summary = pd.concat([summary, pd.DataFrame([average])], ignore_index=True)
        summary_path = run_dir / f"{len(folds)}Fold_{label}_Corrected_Summary.csv"
        summary.to_csv(summary_path, index=False)

        stats = {"Run_ID": run_id, "Mode": mode, "Folds": len(folds), "SD_ddof": 1}
        for column in metric_columns:
            stats[f"{column}_mean"] = fold_frame[column].mean()
            stats[f"{column}_std"] = (
                fold_frame[column].std(ddof=1) if len(fold_frame) > 1 else float("nan")
            )
        stats_path = run_dir / f"{len(folds)}Fold_{label}_Corrected_Stats.csv"
        pd.DataFrame([stats]).to_csv(stats_path, index=False)

        for inference, prefix in (("standalone", "Standalone"), ("blended", "Blended")):
            row = {"Model": label, "Inference_Mode": inference}
            reference = main_by_inference[inference]
            for metric in METRICS:
                value = float(fold_frame[f"{prefix}_Test_{metric}"].mean())
                row[metric] = value
                row[f"Delta_{metric}_vs_Full"] = value - reference[metric]
            comparison_rows.append(row)

        print(f"Validated {mode}: {run_dir}")
        print(summary.to_string(index=False))

    output_dir = (
        ABLATION_ROOT / "results" / f"Run_Ablations_Corrected_{run_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(comparison_rows)
    comparison_path = output_dir / "Ablation_Comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print("=" * 96)
    print(comparison.to_string(index=False))
    print(f"Ablation comparison: {comparison_path}")
    print("Corrected ablation validation passed.")


if __name__ == "__main__":
    main()
