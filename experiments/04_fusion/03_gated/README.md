# Gated fusion

- Experiment ID: `fusion_gated`
- Group: `fusion`
- Entrypoint: `code/Train_5Fold_Gated_Dynamic.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline`
- Expected summary: `results/**/5Fold_Gated_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/04_fusion/03_gated"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Gated fusion.
