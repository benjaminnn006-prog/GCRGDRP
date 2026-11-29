# Adversarial-weight sensitivity

- Experiment ID: `robustness_sensitivity`
- Group: `robustness`
- Entrypoint: `code/Train_Sensitivity.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline`
- Expected summary: `results/**/Sensitivity_Results.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/05_robustness/04_hyperparameter_sensitivity"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Sensitivity analysis for lambda_adv.
