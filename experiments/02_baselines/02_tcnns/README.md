# tCNNS

- Experiment ID: `baseline_tcnns`
- Group: `baseline`
- Entrypoint: `code/Train_tCNNS_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `(none)`
- Expected summary: `results/**/tCNNS_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/02_baselines/02_tcnns"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Sequence-style neural baseline.
