# GAT

- Experiment ID: `baseline_gat`
- Group: `baseline`
- Entrypoint: `code/Train_GAT_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `(none)`
- Expected summary: `results/**/GAT_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/02_baselines/04_gat"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Graph attention baseline.
