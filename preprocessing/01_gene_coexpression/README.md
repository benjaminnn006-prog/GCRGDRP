# Gene co-expression preprocessing

- Experiment ID: `preprocess_coexpression`
- Group: `preprocessing`
- Entrypoint: `code/Build_GeneCoExp_Data.py`
- Default arguments: `(none)`
- GPU required: `0`
- Dependencies: `(none)`
- Expected summary: `results/**/GeneCoExp_dict.pkl`
- Publication rerun: `no`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/preprocessing/01_gene_coexpression"
bash run.sh
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

The packaged GeneCoExp_dict.pkl can be reused unless preprocessing is intentionally repeated.
