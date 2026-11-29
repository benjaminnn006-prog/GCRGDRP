# Data Directory Instructions

## 1. Included in This Repository (`data/gdsc/`)
The following files are tracked directly in `data/gdsc/` to ensure full reproducibility of the five-fold cross-validation protocol:
- `gene_list_sel.txt` — List of 735 selected genes shared across GDSC and CCLE.
- `SMILES_dict.pkl` — Canonical SMILES strings for the 220 GDSC drugs.
- `GRAPH_dict.pkl` — RDKit molecular graph adjacency lists and bond topology for the 220 GDSC drugs.
- `lenient_split_fold_0_dataset.csv` — Complete filtered GDSC drug response dataset (159,114 unique drug–cell-line pairs).
- `lenient_split_fold_{0..4}_validation.csv` — Five-fold cross-validation validation splits (28,640 pairs per fold).
- `lenient_split_test.csv` — Fixed reference split (15,912 pairs).

## 2. Large Feature Matrices & Public Data Sources
Due to GitHub's single-file size limits, large feature dictionaries and raw external pharmacogenomic tables (>20 MB) should be placed in `data/gdsc/` and `data/ccle/` before training:
- **GDSC Repository** (https://www.cancerrxgene.org/):
  - `data/gdsc/RMA_dict.pkl` — RMA-normalized 735-gene expression dictionary across 962 GDSC cell lines.
  - `data/gdsc/GeneCoExp_dict.pkl` — Generated automatically by running `preprocessing/01_gene_coexpression/run.sh`.
  - `data/gdsc/MolGNet_dict.pkl` — Pretrained 768-dimensional atom-level MolGNet embeddings for the 220 GDSC drugs.
- **CCLE / DepMap Repository** (https://depmap.org/portal/):
  - `data/ccle/CCLE_Expression.csv` — CCLE cell-line transcriptomic profiles.
  - `data/ccle/CCLE_IC50.csv` — CCLE pharmacogenomic response measurements (40,077 records covering 33,129 distinct drug–cell-line pairs across 732 cell lines and 111 overlapping drugs).
