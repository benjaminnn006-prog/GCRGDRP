# NoGAN

- Experiment ID: `ablation_no_adversarial`
- Group: `ablation`
- Entrypoint: `code/Train_NoGAN_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline`
- Expected summary: `results/**/NoGAN_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/03_ablations/03_no_adversarial"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Removes adversarial regularization.
