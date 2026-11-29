# Legacy sparsity analysis

- Experiment ID: `robustness_sparsity`
- Group: `robustness`
- Entrypoint: `code/Train_Sparsity.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `(none)`
- Expected summary: `results/**/Robustness_Results_New.csv`
- Publication rerun: `no`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/05_robustness/03_sparsity"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Exploratory legacy script; not included in the required publication rerun.
