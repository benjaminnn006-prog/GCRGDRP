# DeepCDR

- Experiment ID: `baseline_deepcdr`
- Group: `baseline`
- Entrypoint: `code/Train_DeepCDR_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `(none)`
- Expected summary: `results/**/DeepCDR_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/02_baselines/05_deepcdr"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Molecular graph baseline.
