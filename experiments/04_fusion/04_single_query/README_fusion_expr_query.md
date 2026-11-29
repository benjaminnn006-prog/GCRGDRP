# Expression query

- Experiment ID: `fusion_expr_query`
- Group: `fusion`
- Entrypoint: `code/Train_5Fold_SingleQuery_Dynamic.py`
- Default arguments: `--mode expr`
- GPU required: `1`
- Dependencies: `main_baseline`
- Expected summary: `results/**/5Fold_ExprOnly_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/04_fusion/04_single_query"
bash run.sh --mode expr
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Expression-only attention query.
