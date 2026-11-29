# Random Forest

- Experiment ID: `baseline_rf`
- Group: `baseline`
- Entrypoint: `code/Train_RF_5Fold.py`
- Default arguments: `(none)`
- GPU required: `0`
- Dependencies: `(none)`
- Expected summary: `results/**/RF_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/02_baselines/01_random_forest"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

CPU baseline.
