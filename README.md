# GCRGDRP: Integrating Gene Co-expression Context and Residual Graph Convolution for Cancer Drug Response Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](environment/environment.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](environment/requirements-core.txt)

Official PyTorch implementation, preprocessing pipeline, and five-fold cross-validation split manifests for **"GCRGDRP: Integrating Gene Co-expression Context and Residual Graph Convolution for Cancer Drug Response Prediction"**.

<p align="center">
  <img src="figures/Figure1_GCMG_DRP_Framework.png" width="850" alt="GCRGDRP Framework Overview">
</p>

---

## 1. Overview

**GCRGDRP** is an interpretable deep learning framework designed for preclinical cancer drug response prediction ($\mathrm{LN\,IC50}$ regression) without relying on external protein–protein interaction (PPI) networks:

- **Complementary Cellular Representations**: Combines global transcriptomic compression via a pretrained symmetric **Denoising Autoencoder (DAE)** ($5{,}757 \rightarrow 2{,}048 \rightarrow 1{,}024 \rightarrow 512$) with 512-dimensional gene co-expression context embeddings pooled from **Node2Vec** over a shared gene co-expression network ($|\rho_{ij}| > \tau = 0.6$, top $K=256$ active genes per cell line).
- **Residual Molecular Graph Refinement**: Refines 768-dimensional pretrained **MolGNet** atom representations through a trainable single-layer **Residual Graph Convolutional Network (Residual GCN, $L=1$)** with layer normalization over chemical bond topology.
- **Dual-Query Cross-Modal Attention**: Uses both the global transcriptomic vector and the gene co-expression context vector as separate biological queries in scaled dot-product cross-attention over refined drug atom representations.
- **Conditional Adversarial Regularization & Warm-Start Blending**: Trained jointly with Mean Squared Error (MSE) and **Conditional Adversarial Regularization** ($\lambda_{\mathrm{adv}} = 0.005$) on predicted responses, with optional warm-start blended inference.

---

## 2. Repository Structure

```text
GCRGDRP/
├── PROJECT_ROOT                  # Root marker file resolved automatically by shared/project_paths.py
├── data/
│   ├── gdsc/                     # GDSC 5-fold cross-validation split manifests, 5,757-gene list, SMILES & molecular graphs
│   └── ccle/                     # External CCLE transfer evaluation directory (see data/README.md)
├── environment/
│   ├── environment.yml           # Conda environment specification
│   └── requirements-core.txt     # Core Python package dependencies
├── shared/
│   ├── project_paths.py          # Unified path resolution
│   └── splits.py                 # Deterministic 5-fold CV split loader (training / validation / test exclusivity audit)
├── preprocessing/
│   ├── 01_gene_coexpression/     # Pearson correlation network construction (|rho_ij| > 0.6) & Node2Vec training
│   └── 02_expression_pretraining/# Denoising Autoencoder (DAE) pretraining on 5,757-gene RMA expression profiles
├── experiments/
│   ├── 01_main/                  # GCRGDRP (Standalone & Warm-start Blended) and GeneCoExp baseline
│   ├── 02_baselines/             # Baseline models (Random Forest, tCNNS, MOLI, GAT, DeepCDR, GraphDRP, etc.)
│   ├── 03_ablations/             # Component ablations (NoGene, NoCoExp, NoGAN, NoRes) & ResGCN depth analysis (L=1,2,3)
│   ├── 04_fusion/                # Fusion operator (Concat, Add, Gated) & Single-Query cross-attention ablations
│   ├── 05_robustness/            # Expression Gaussian noise perturbation, training data reduction, and lambda_adv sensitivity
│   ├── 06_external_validation/   # Direct cross-dataset transfer evaluation on the aligned CCLE cohort
│   └── 07_analysis/              # Stratified reliability diagnostics, case studies, atom attention, and t-SNE visualization
├── manifests/
│   ├── experiments.csv           # Master index of all experiments, entrypoints, and hyperparameters
│   ├── split_manifest.csv        # Audit summary of the 5-fold GDSC splits (159,114 drug-cell-line pairs)
│   └── verification_report.json  # Automated split exclusivity verification report
└── scripts/                      # Audit, preflight check, and result aggregation utilities
```

---

## 3. Environment Setup

Create and activate the Conda environment:

```bash
conda env create -f environment/environment.yml
conda activate gcmg-drp
```

Or install dependencies directly via `pip`:

```bash
pip install -r environment/requirements-core.txt
```

Set the project root environment variable before running scripts:

```bash
export GCMG_PROJECT_ROOT="$(pwd)"
```

---

## 4. Data & Five-Fold Cross-Validation Splits

All five-fold cross-validation split indices and molecular graph structures are included directly under `data/gdsc/`:
- `data/gdsc/SMILES_dict.pkl` & `data/gdsc/GRAPH_dict.pkl`: Canonical SMILES strings and RDKit molecular bond graphs for the GDSC compounds.
- `data/gdsc/lenient_split_fold_0_dataset.csv`: Full curated GDSC response benchmark ($159{,}114$ drug–cell line response pairs across $957$ cell lines and $206$ anticancer drugs).
- `data/gdsc/lenient_split_fold_{0..4}_validation.csv` & `data/gdsc/lenient_split_test.csv`: Deterministic five-fold development partitions ($143{,}204$ development pairs) and the fixed held-out test set ($15{,}910$ pairs across $953$ cell lines and $206$ drugs).
- Aligned CCLE external validation cohort: $40{,}077$ response records ($33{,}129$ distinct drug–cell line pairs) across $727$ cell lines and $93$ shared drugs.

To verify split integrity and zero pair leakage across all five folds:

```bash
python scripts/audit_splits.py
```

For raw GDSC RMA gene expression matrices (`RMA_dict.pkl`, $1{,}018$ cell lines $\times 5{,}757$ genes), pretrained MolGNet atom features (`MolGNet_dict.pkl`), and CCLE external validation matrices (`CCLE_Expression.csv`, `CCLE_IC50.csv`), please refer to [`data/README.md`](data/README.md).

---

## 5. Reproducing Experiments

### Step 1: Preprocessing (Gene Co-expression Graph & DAE Pretraining)

```bash
# 1. Construct gene co-expression network (|rho_ij| > 0.6) and learn 512-dim Node2Vec embeddings
cd "$GCMG_PROJECT_ROOT/preprocessing/01_gene_coexpression"
bash run.sh

# 2. Pretrain the symmetric Denoising Autoencoder (DAE: 5757 -> 2048 -> 1024 -> 512)
cd "$GCMG_PROJECT_ROOT/preprocessing/02_expression_pretraining"
bash run.sh
```

### Step 2: Training & Evaluating GCRGDRP (5-Fold Cross-Validation)

```bash
# Train the matched GeneCoExp warm-start predictor and adversarial GCRGDRP model across 5 folds
cd "$GCMG_PROJECT_ROOT/experiments/01_main/01_gene_coexpression_baseline"
bash run.sh

cd "$GCMG_PROJECT_ROOT/experiments/01_main/02_gcmg_drp"
bash run.sh
```

### Step 3: Component Ablations, Fusion Comparisons, and Robustness Stress Tests

```bash
# Component ablations (NoGene, NoCoExp, NoGAN, NoRes) & ResGCN depth analysis (L=1, 2, 3)
python "$GCMG_PROJECT_ROOT/experiments/03_ablations/publication/Train_Publication_Ablation_v6.py"

# Fusion operator (Concat, Add, Gated) & biological query ablations
python "$GCMG_PROJECT_ROOT/experiments/04_fusion/publication/Train_Publication_Fusion_v8.py"

# Robustness analyses (expression noise, training data reduction, adversarial weight lambda_adv sensitivity)
cd "$GCMG_PROJECT_ROOT/experiments/05_robustness/01_expression_perturbation" && bash run.sh
cd "$GCMG_PROJECT_ROOT/experiments/05_robustness/02_data_efficiency" && bash run.sh
cd "$GCMG_PROJECT_ROOT/experiments/05_robustness/04_hyperparameter_sensitivity" && bash run.sh
```

### Step 4: Direct Cross-Dataset Transfer on CCLE

```bash
cd "$GCMG_PROJECT_ROOT/experiments/06_external_validation/01_ccle"
bash run.sh
```

---

## 6. License

This project is released under the [MIT License](LICENSE).
