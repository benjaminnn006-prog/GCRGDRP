# GCMG-DRP

- Experiment ID: `main_gcmg`
- Group: `main`
- Entrypoint: `code/Train_RegGAN_5Fold_Optimized.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline`
- Expected summary: `results/**/5Fold_RegGAN_Optimized_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/01_main/02_gcmg_drp"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Main blended predictor trained from the corrected five-fold baseline.
