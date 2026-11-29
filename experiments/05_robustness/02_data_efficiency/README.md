# Data efficiency

- Experiment ID: `robustness_data_efficiency`
- Group: `robustness`
- Entrypoint: `code/Run_DataEfficiency_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `(none)`
- Expected summary: `results/**/DataEfficiency_5Fold_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/05_robustness/02_data_efficiency"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Retrains the complete two-stage workflow at five training ratios.
