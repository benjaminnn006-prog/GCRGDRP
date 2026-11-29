# CCLE external validation

- Experiment ID: `external_ccle`
- Group: `external`
- Entrypoint: `code/Run_CCLE_Validation_Aligned_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline|main_gcmg`
- Expected summary: `results/**/CCLE_Aligned_5Fold_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/06_external_validation/01_ccle"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Uses the corrected GDSC-trained checkpoints without CCLE fitting.
