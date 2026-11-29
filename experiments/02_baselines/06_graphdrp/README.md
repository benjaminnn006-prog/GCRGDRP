# GraphDRP

- Experiment ID: `baseline_graphdrp`
- Group: `baseline`
- Entrypoint: `code/Train_GraphDRP_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `(none)`
- Expected summary: `results/**/GraphDRP_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/02_baselines/06_graphdrp"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Molecular graph baseline.
