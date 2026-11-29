# Analysis and Figure Generation

Run the corrected training pipeline before using this directory.

The first supported analysis step is:

```bash
cd "$GCMG_PROJECT_ROOT"
python scripts/collect_results.py
```

This command searches only the new experiment `results/` directories and
creates:

- `01_benchmark/results/All_Corrected_Fold_Metrics.csv`
- `01_benchmark/results/Corrected_Experiment_Summary.csv`
- `01_benchmark/results/Result_Source_Manifest.csv`

The copied plotting scripts are retained as analysis templates. Some were
originally written around fixed historical values or timestamped paths. Do not
use their figures for the revised manuscript until their inputs have been
replaced by the freshly collected corrected results.
