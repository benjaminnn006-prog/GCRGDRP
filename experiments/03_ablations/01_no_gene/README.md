# NoGene

- Experiment ID: `ablation_no_gene`
- Group: `ablation`
- Entrypoint: `code/Train_NoGene_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `main_baseline`
- Expected summary: `results/**/NoGene_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/03_ablations/01_no_gene"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Removes informative cellular representations.
