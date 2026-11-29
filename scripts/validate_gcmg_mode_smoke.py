#!/usr/bin/env python3
"""Validate the explicit inference-mode outputs from one GCMG smoke fold."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "experiments" / "01_main" / "02_gcmg_drp" / "results"
REQUIRED_COLUMNS = [
    "GeneCoExp_Test_PCC",
    "WarmStart_Test_PCC",
    "Adversarial_Test_PCC",
    "Blended_Test_PCC",
    "Adversarial_Test_R2",
    "Blended_Test_R2",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--expected-genecoexp-pcc", type=float, default=None)
    parser.add_argument("--tolerance", type=float, default=5e-4)
    args = parser.parse_args()

    run_dir = RESULTS_ROOT / f"Run_5Fold_RegGAN_Optimized_{args.run_id}"
    summary_path = run_dir / f"Fold{args.fold}_Summary.csv"
    checkpoint_path = run_dir / f"Best_RegGAN_Fold{args.fold}.pkl"
    standalone_checkpoint_path = run_dir / f"Best_RegGAN_Standalone_Fold{args.fold}.pkl"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing smoke summary: {summary_path}")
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
    if len(frame) != 1 or int(frame.iloc[0]["Fold"]) != args.fold:
        raise ValueError(f"Invalid fold row in {summary_path}")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing explicit inference-mode columns: {missing}")
    if frame[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("NaN found in explicit inference-mode metrics")

    if args.expected_genecoexp_pcc is not None:
        observed = float(frame.iloc[0]["GeneCoExp_Test_PCC"])
        difference = abs(observed - args.expected_genecoexp_pcc)
        if difference > args.tolerance:
            raise ValueError(
                "GeneCoExp checkpoint re-evaluation did not reproduce the baseline: "
                f"observed={observed:.9f}, expected={args.expected_genecoexp_pcc:.9f}, "
                f"difference={difference:.9f}, tolerance={args.tolerance:.9f}"
            )

    print(frame[["Fold", *REQUIRED_COLUMNS]].to_string(index=False))
    print(f"GCMG inference-mode smoke validation passed: {run_dir}")


if __name__ == "__main__":
    main()
