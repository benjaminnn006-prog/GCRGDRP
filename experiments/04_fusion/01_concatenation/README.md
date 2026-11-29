# Concatenation

- Experiment ID: `fusion_concat`
- Group: `fusion`
- Entrypoint: `code/Train_5Fold_Concat_Dynamic.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline`
- Expected summary: `results/**/5Fold_Concat_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/04_fusion/01_concatenation"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Static concatenation fusion.
