#!/usr/bin/env python3
"""Collect the two pre-specified CCLE expression-alignment protocols."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "experiments" / "06_external_validation" / "01_ccle" / "results"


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
    rows = []
    for scaling in ("historical_zscore", "direct"):
        run_dir = RESULTS_ROOT / f"Run_CCLE_Corrected_{run_id}_{scaling}"
        summary_path = run_dir / "CCLE_Aligned_5Fold_Summary.csv"
        metadata_path = run_dir / "CCLE_Aligned_Metadata.txt"
        prediction_path = run_dir / "CCLE_Aligned_5Fold_Predictions.csv"
        for path in (summary_path, metadata_path, prediction_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing CCLE output: {path}")
        frame = pd.read_csv(summary_path)
        average = frame[frame["Fold"].astype(str) == "Average"].copy()
        if len(average) != 3:
            raise ValueError(f"Expected three CCLE inference modes: {summary_path}")
        average.insert(0, "Expression_Scaling", scaling)
        rows.append(average)

    comparison = pd.concat(rows, ignore_index=True)
    metric_columns = ["PCC", "SCC", "R2", "RMSE", "MSE"]
    if comparison[metric_columns].isna().any().any():
        raise ValueError("NaN found in CCLE metrics")
    output_dir = RESULTS_ROOT / f"Run_CCLE_Corrected_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "CCLE_Protocol_Comparison.csv"
    comparison.to_csv(output_path, index=False)
    print(comparison.to_string(index=False))
    print(f"Corrected CCLE validation passed: {output_path}")


if __name__ == "__main__":
    main()
