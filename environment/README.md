# GCMG-DRP Server Environment

The target server is Rocky Linux 9.7 with NVIDIA A100 40 GB GPUs. The package
expects the Conda environment `gcmg-drp` under:

```text
/raid29/bing/GCMG_DRP_Server/miniconda3/envs/gcmg-drp
```

## Create the environment

Run these commands only if the environment has not already been created:

```bash
source /raid29/bing/GCMG_DRP_Server/miniconda3/etc/profile.d/conda.sh
conda env create -f /raid29/bing/GCMG_DRP_Server/Task1_Server/environment/environment.yml
conda activate gcmg-drp

python -m pip install \
  torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu126

python -m pip install torch_geometric

# SciPy must already be installed before this --no-index command.
python -m pip install \
  pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  --no-index \
  -f https://data.pyg.org/whl/torch-2.6.0+cu126.html
```

## Activate and verify

```bash
source /raid29/bing/GCMG_DRP_Server/miniconda3/etc/profile.d/conda.sh
conda activate gcmg-drp
cd /raid29/bing/GCMG_DRP_Server/Task1_Server
export GCMG_PROJECT_ROOT="$PWD"

python -c "import torch, torch_geometric, scipy; print(torch.__version__); print(torch.cuda.is_available())"
python scripts/audit_splits.py
python scripts/verify_package.py
```

The CUDA check should be run inside a Slurm GPU allocation when the login node
does not expose a GPU:

```bash
srun -p gpup1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 \
  python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```
