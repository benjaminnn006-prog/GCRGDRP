# NoCoExp

- Experiment ID: `ablation_no_coexpression`
- Group: `ablation`
- Entrypoint: `code/Train_NoCoExp_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline`
- Expected summary: `results/**/NoCoExp_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/03_ablations/02_no_coexpression"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Removes the co-expression branch.
