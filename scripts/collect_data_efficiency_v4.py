#!/usr/bin/env python3
"""Collect corrected ratio/fold tasks and append the accepted 100% reference."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RESULTS_ROOT = (
    PROJECT_ROOT / "experiments" / "05_robustness" / "02_data_efficiency" / "results"
)


def token(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not value:
        raise ValueError("run ID must contain a letter or number")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--main-result-dir", required=True)
    args = parser.parse_args()

    run_id = token(args.run_id)
    run_dir = RESULTS_ROOT / f"Run_DataEfficiency_Corrected_{run_id}"
    main_dir = Path(args.main_result_dir).resolve()
    main_summary_path = main_dir / "5Fold_RegGAN_Optimized_Summary.csv"
    if not main_summary_path.is_file():
        raise FileNotFoundError(f"Missing accepted main summary: {main_summary_path}")

    rows: list[pd.DataFrame] = []
    for ratio in (0.2, 0.4, 0.6, 0.8):
        ratio_dir = run_dir / f"ratio_{int(round(ratio * 100)):03d}"
        for fold in range(5):
            path = ratio_dir / f"Fold{fold}_Summary.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing data-efficiency fold summary: {path}")
            frame = pd.read_csv(path)
            if len(frame) != 1 or int(frame.iloc[0]["fold"]) != fold:
                raise ValueError(f"Invalid fold row: {path}")
            if not np.isclose(float(frame.iloc[0]["ratio"]), ratio):
                raise ValueError(f"Ratio mismatch: {path}")
            rows.append(frame)

    main = pd.read_csv(main_summary_path)
    main = main[main["Fold"].astype(str) != "Average"].copy()
    if len(main) != 5:
        raise ValueError("Accepted main summary must contain five fold rows")
    for _, source in main.iterrows():
        fold = int(source["Fold"])
        from shared.splits import load_fold_dataframes
        train_frame, _, _ = load_fold_dataframes(PROJECT_ROOT / "data" / "gdsc", fold)
        rows.append(
            pd.DataFrame(
                [{
                    "fold": fold,
                    "ratio": 1.0,
                    "train_size": len(train_frame),
                    "baseline_checkpoint": "accepted_full_baseline",
                    "baseline_test_pcc": source["GeneCoExp_Test_PCC"],
                    "baseline_test_r2": source["GeneCoExp_Test_R2"],
                    "baseline_test_rmse": source["GeneCoExp_Test_RMSE"],
                    "baseline_test_mse": source["GeneCoExp_Test_MSE"],
                    "reggan_test_pcc": source["Blended_Test_PCC"],
                    "reggan_test_r2": source["Blended_Test_R2"],
                    "reggan_test_rmse": source["Blended_Test_RMSE"],
                    "reggan_test_mse": source["Blended_Test_MSE"],
                    "reggan_checkpoint": str(main_dir / f"Best_RegGAN_Fold{fold}.pkl"),
                }]
            )
        )

    folds = pd.concat(rows, ignore_index=True).sort_values(["ratio", "fold"])
    metric_columns = [
        "baseline_test_pcc", "baseline_test_r2", "baseline_test_rmse", "baseline_test_mse",
        "reggan_test_pcc", "reggan_test_r2", "reggan_test_rmse", "reggan_test_mse",
    ]
    if folds[metric_columns].isna().any().any():
        raise ValueError("NaN found in data-efficiency metrics")

    summary_rows = []
    for ratio, frame in folds.groupby("ratio", sort=True):
        row = {
            "Ratio": ratio,
            "TrainSizeMean": frame["train_size"].mean(),
            "Folds": len(frame),
            "SD_ddof": 1,
        }
        for column in metric_columns:
            row[f"{column}_mean"] = frame[column].mean()
            row[f"{column}_std"] = frame[column].std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    run_dir.mkdir(parents=True, exist_ok=True)
    all_path = run_dir / "DataEfficiency_5Fold_AllRuns.csv"
    summary_path = run_dir / "DataEfficiency_5Fold_Summary.csv"
    folds.to_csv(all_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Corrected data-efficiency validation passed: {summary_path}")


if __name__ == "__main__":
    main()
