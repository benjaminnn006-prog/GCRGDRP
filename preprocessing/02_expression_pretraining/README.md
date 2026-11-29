# Denoising autoencoder pretraining

- Experiment ID: `preprocess_dae`
- Group: `preprocessing`
- Entrypoint: `code/PreTrain.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `(none)`
- Expected summary: `results/**/PreTrain.pkl`
- Publication rerun: `no`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/preprocessing/02_expression_pretraining"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

The packaged PreTrain.pkl can be reused unless expression pretraining is intentionally repeated.
