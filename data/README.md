# Data Directory Instructions

## 1. Included Directly in This Repository (`data/gdsc/`)
All preprocessed GDSC input matrices, molecular graphs, and deterministic five-fold cross-validation split files required to run the full GCRGDRP pipeline out of the box are tracked directly in `data/gdsc/`:
- `gene_list_sel.txt` — Ordered list of 5,757 genes shared across DAE encoding and gene co-expression graph construction.
- `RMA_dict.pkl` — RMA-normalized 5,757-gene expression profiles across 1,018 GDSC cell lines.
- `GeneCoExp_dict.pkl` — 512-dimensional Node2Vec gene embeddings learned from the shared gene co-expression network ($|\rho_{ij}| > \tau = 0.6$). Can also be regenerated from `RMA_dict.pkl` via `preprocessing/01_gene_coexpression/run.sh`.
- `MolGNet_dict.pkl` — Pretrained 768-dimensional atom-level MolGNet embeddings for the GDSC compounds.
- `SMILES_dict.pkl` — Canonical SMILES strings for the GDSC compounds.
- `GRAPH_dict.pkl` — RDKit molecular graph adjacency lists and chemical bond topology.
- `lenient_split_fold_0_dataset.csv` — Curated GDSC drug response benchmark (159,114 drug–cell line response pairs across 957 cell lines and 206 anticancer drugs).
- `lenient_split_fold_{0..4}_validation.csv` — Five-fold cross-validation validation partitions (143,204 development pairs in total).
- `lenient_split_test.csv` — Fixed held-out pairwise test set (15,910 pairs across 953 cell lines and 206 drugs).

## 2. Pretrained DAE Checkpoint (`artifacts/expression_encoder/PreTrain.pkl`)
Because `PreTrain.pkl` (~110 MB) exceeds GitHub's 100 MB single-file limit, generate it directly from `data/gdsc/RMA_dict.pkl` before running supervised training:
```bash
cd preprocessing/02_expression_pretraining
bash run.sh
```
This script trains the symmetric Denoising Autoencoder ($5{,}757 \rightarrow 2{,}048 \rightarrow 1{,}024 \rightarrow 512$) for 1,000 epochs and automatically writes the checkpoint to `artifacts/expression_encoder/PreTrain.pkl`.

## 3. External Cross-Dataset Transfer (`data/ccle/`)
Raw external pharmacogenomic tables (>100 MB) can be obtained from the public DepMap / CCLE portal (https://depmap.org/portal/) and GDSC portal (https://www.cancerrxgene.org/) and placed in `data/ccle/`:
- `data/ccle/CCLE_Expression.csv` — External cell-line transcriptomic profiles aligned to the 5,757-gene GDSC order.
- `data/ccle/CCLE_IC50.csv` — External drug response records (40,077 response records corresponding to 33,129 distinct drug–cell line pairs across 727 cell lines and 93 shared drugs).
