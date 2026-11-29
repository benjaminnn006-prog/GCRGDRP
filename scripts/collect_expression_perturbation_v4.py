#!/usr/bin/env python3
"""Validate and aggregate corrected expression-noise tasks."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = (
    PROJECT_ROOT / "experiments" / "05_robustness" / "01_expression_perturbation" / "results"
)


def token(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not value:
        raise ValueError("run ID must contain a letter or number")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run_id = token(args.run_id)
    run_dir = RESULTS_ROOT / f"Run_ExpressionPerturbation_Corrected_{run_id}"

    rows = []
    for noise in (0.0, 0.05, 0.10, 0.15, 0.20):
        replicates = (0,) if noise == 0 else range(5)
        for replicate in replicates:
            path = run_dir / f"noise_{int(round(noise * 100)):03d}" / f"Replicate{replicate}_Summary.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing perturbation task: {path}")
            frame = pd.read_csv(path)
            average = frame[frame["Fold"].astype(str) == "Average"].copy()
            if len(average) != 1:
                raise ValueError(f"Invalid Average row: {path}")
            rows.append(average)

    all_runs = pd.concat(rows, ignore_index=True)
    metric_columns = [c for c in all_runs.columns if c.endswith(("_PCC", "_R2", "_RMSE", "_MSE"))]
    if all_runs[metric_columns].isna().any().any():
        raise ValueError("NaN found in perturbation metrics")

    summary_rows = []
    for noise, frame in all_runs.groupby("Noise_Level", sort=True):
        row = {"Noise_Level": noise, "Replicates": len(frame), "SD_ddof": 1 if len(frame) > 1 else 0}
        for column in metric_columns:
            row[f"{column}_mean"] = frame[column].mean()
            row[f"{column}_std"] = frame[column].std(ddof=1) if len(frame) > 1 else 0.0
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    all_path = run_dir / "ExpressionPerturbation_AllRuns.csv"
    summary_path = run_dir / "ExpressionPerturbation_Summary.csv"
    all_runs.to_csv(all_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Corrected expression-perturbation validation passed: {summary_path}")


if __name__ == "__main__":
    main()
