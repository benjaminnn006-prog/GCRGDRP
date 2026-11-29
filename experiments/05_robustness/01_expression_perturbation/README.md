# Expression perturbation

- Experiment ID: `robustness_perturbation`
- Group: `robustness`
- Entrypoint: `code/Test_Perturbation.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline|main_gcmg`
- Expected summary: `results/**/Robustness_Results_Final.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/05_robustness/01_expression_perturbation"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Test-time expression noise and molecular-edge perturbation.
