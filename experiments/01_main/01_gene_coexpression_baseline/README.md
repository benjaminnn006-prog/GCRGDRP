# GeneCoExp baseline

- Experiment ID: `main_baseline`
- Group: `main`
- Entrypoint: `code/Train_GeneCoExp_5Fold.py`
- Default arguments: `(none)`
- GPU required: `1`
- Dependencies: `(none)`
- Expected summary: `results/**/5Fold_Summary.csv`
- Publication rerun: `yes`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/experiments/01_main/01_gene_coexpression_baseline"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

Must finish before GCMG-DRP and all warm-started experiments.
