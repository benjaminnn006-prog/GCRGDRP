#!/usr/bin/env python3
"""Validate the four Phase-4 smoke tasks before formal arrays are submitted."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "collect_ccle_v4.py"), "--run-id", args.run_id],
        check=True,
    )

    perturb = (
        PROJECT_ROOT / "experiments" / "05_robustness" / "01_expression_perturbation"
        / "results" / f"Run_ExpressionPerturbation_Corrected_{args.run_id}"
        / "noise_000" / "Replicate0_Summary.csv"
    )
    if not perturb.is_file():
        raise FileNotFoundError(f"Missing zero-noise smoke output: {perturb}")
    perturb_frame = pd.read_csv(perturb)
    average = perturb_frame[perturb_frame["Fold"].astype(str) == "Average"]
    if len(average) != 1 or average[["Blended_PCC", "Blended_R2"]].isna().any().any():
        raise ValueError("Invalid zero-noise perturbation smoke output")

    dataeff_dir = (
        PROJECT_ROOT / "experiments" / "05_robustness" / "02_data_efficiency"
        / "results" / f"Run_DataEfficiency_Corrected_{args.run_id}_smoke" / "ratio_020"
    )
    dataeff = dataeff_dir / "Fold0_Summary.csv"
    if not dataeff.is_file():
        raise FileNotFoundError(f"Missing data-efficiency smoke output: {dataeff}")
    frame = pd.read_csv(dataeff)
    required = ["baseline_test_pcc", "reggan_test_pcc", "reggan_test_r2"]
    if len(frame) != 1 or frame[required].isna().any().any():
        raise ValueError("Invalid data-efficiency smoke output")
    for checkpoint in (dataeff_dir / "Best_Baseline_Fold0.pkl", dataeff_dir / "Best_RegGAN_Fold0.pkl"):
        if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000:
            raise FileNotFoundError(f"Missing smoke checkpoint: {checkpoint}")

    print("Phase 4 smoke validation passed.")
    print(f"Zero-noise blended PCC: {float(average.iloc[0]['Blended_PCC']):.6f}")
    print(frame[required].to_string(index=False))


if __name__ == "__main__":
    main()
