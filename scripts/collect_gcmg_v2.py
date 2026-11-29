#!/usr/bin/env python3
"""Validate and aggregate five independent GCMG-DRP fold jobs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "experiments" / "01_main" / "02_gcmg_drp" / "results"
PRIMARY_METRIC_COLUMNS = ["Val_PCC", "Test_PCC", "Test_R2", "Test_RMSE", "Test_MSE"]
MODE_PREFIXES = ("GeneCoExp_", "WarmStart_", "Adversarial_", "Blended_")


def normalized_run_id(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not token:
        raise ValueError("run ID must contain at least one letter or number")
    return token


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    run_id = normalized_run_id(args.run_id)
    run_dir = RESULTS_ROOT / f"Run_5Fold_RegGAN_Optimized_{run_id}"
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Result directory does not exist: {run_dir}")

    rows: list[pd.DataFrame] = []
    for fold in range(5):
        summary_path = run_dir / f"Fold{fold}_Summary.csv"
        checkpoint_path = run_dir / f"Best_RegGAN_Fold{fold}.pkl"
        standalone_checkpoint_path = run_dir / f"Best_RegGAN_Standalone_Fold{fold}.pkl"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing fold summary: {summary_path}")
        if not checkpoint_path.is_file() or checkpoint_path.stat().st_size < 1_000_000:
            raise FileNotFoundError(f"Missing or implausibly small checkpoint: {checkpoint_path}")
        if (
            not standalone_checkpoint_path.is_file()
            or standalone_checkpoint_path.stat().st_size < 1_000_000
        ):
            raise FileNotFoundError(
                "Missing or implausibly small standalone checkpoint: "
                f"{standalone_checkpoint_path}"
            )

        frame = pd.read_csv(summary_path)
        if len(frame) != 1 or int(frame.iloc[0]["Fold"]) != fold:
            raise ValueError(f"Invalid fold row in {summary_path}")
        missing = [column for column in PRIMARY_METRIC_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns in {summary_path}: {missing}")
        if frame[PRIMARY_METRIC_COLUMNS].isna().any().any():
            raise ValueError(f"NaN metric found in {summary_path}")
        rows.append(frame)

    folds = pd.concat(rows, ignore_index=True).sort_values("Fold")
    metric_columns = [
        column
        for column in folds.columns
        if column in PRIMARY_METRIC_COLUMNS or column.startswith(MODE_PREFIXES)
    ]
    mode_columns = [column for column in metric_columns if column.startswith(MODE_PREFIXES)]
    if mode_columns and folds[mode_columns].isna().any().any():
        raise ValueError("NaN metric found in an explicit GCMG inference mode")

    summary = folds[["Fold", *metric_columns]].copy()
    average = {"Fold": "Average", **{column: folds[column].mean() for column in metric_columns}}
    summary = pd.concat([summary, pd.DataFrame([average])], ignore_index=True)
    summary_path = run_dir / "5Fold_RegGAN_Optimized_Summary.csv"
    summary.to_csv(summary_path, index=False)

    stats: dict[str, object] = {"Run_ID": run_id, "Folds": 5, "SD_ddof": 1}
    for column in metric_columns:
        stats[f"{column}_mean"] = folds[column].mean()
        stats[f"{column}_std"] = folds[column].std(ddof=1)
    stats_path = run_dir / "5Fold_RegGAN_Optimized_Stats.csv"
    pd.DataFrame([stats]).to_csv(stats_path, index=False)

    print(summary.to_string(index=False))
    print(f"Validated five GCMG-DRP checkpoints in: {run_dir}")
    print(f"Aggregate summary: {summary_path}")
    print(f"Mean and sample SD: {stats_path}")


if __name__ == "__main__":
    main()
