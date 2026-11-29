from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests" / "experiments.csv"
OUTPUT_DIR = ROOT / "experiments" / "07_analysis" / "01_benchmark" / "results"


METRIC_ALIASES = {
    "PCC": ("Test_PCC", "PCC"),
    "R2": ("Test_R2", "R2"),
    "RMSE": ("Test_RMSE", "RMSE"),
    "MSE": ("Test_MSE", "MSE"),
}


def latest_summary(folder: Path, pattern: str) -> Path:
    matches = list((folder / "results").rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"No result matching {pattern!r} under {folder / 'results'}")
    return max(matches, key=lambda path: path.stat().st_mtime)


def fold_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if "Fold" not in frame.columns:
        return frame.copy()
    fold_text = frame["Fold"].astype(str).str.lower()
    return frame.loc[~fold_text.str.contains("average|mean")].copy()


def find_metric(frame: pd.DataFrame, aliases: tuple[str, ...]) -> pd.Series | None:
    for column in aliases:
        if column in frame.columns:
            return pd.to_numeric(frame[column], errors="coerce")
    return None


def main() -> None:
    entries = list(csv.DictReader(MANIFEST.open(encoding="utf-8-sig")))
    fold_records: list[dict[str, object]] = []
    source_records: list[dict[str, str]] = []

    for entry in entries:
        if entry["publication_required"] != "yes":
            continue
        if entry["group"] not in {"main", "baseline", "ablation", "fusion"}:
            continue

        folder = ROOT / entry["folder"]
        try:
            source = latest_summary(folder, entry["summary_pattern"])
        except FileNotFoundError as exc:
            print(f"SKIP {entry['id']}: {exc}")
            continue

        frame = fold_rows(pd.read_csv(source))
        metric_columns = {
            metric: find_metric(frame, aliases)
            for metric, aliases in METRIC_ALIASES.items()
        }
        for position in range(len(frame)):
            record: dict[str, object] = {
                "Experiment_ID": entry["id"],
                "Group": entry["group"],
                "Model": entry["model"],
                "Fold": position,
            }
            for metric, values in metric_columns.items():
                record[metric] = np.nan if values is None else values.iloc[position]
            fold_records.append(record)
        source_records.append(
            {
                "Experiment_ID": entry["id"],
                "Source_CSV": str(source.relative_to(ROOT)),
            }
        )

    if not fold_records:
        raise RuntimeError("No corrected experiment summaries were found.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    folds = pd.DataFrame(fold_records)
    folds.to_csv(OUTPUT_DIR / "All_Corrected_Fold_Metrics.csv", index=False)

    summary_rows = []
    for (experiment_id, group, model), subset in folds.groupby(
        ["Experiment_ID", "Group", "Model"], sort=False
    ):
        row: dict[str, object] = {
            "Experiment_ID": experiment_id,
            "Group": group,
            "Model": model,
            "Runs": len(subset),
        }
        for metric in METRIC_ALIASES:
            values = pd.to_numeric(subset[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = values.mean() if len(values) else np.nan
            row[f"{metric}_std"] = values.std(ddof=1) if len(values) > 1 else np.nan
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "Corrected_Experiment_Summary.csv", index=False)
    pd.DataFrame(source_records).to_csv(
        OUTPUT_DIR / "Result_Source_Manifest.csv", index=False
    )
    print(summary.to_string(index=False))
    print(f"\nResult tables written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
