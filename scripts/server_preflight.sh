#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SERVER_ROOT="$(dirname "$PROJECT_ROOT")"

source "$SERVER_ROOT/miniconda3/etc/profile.d/conda.sh"
conda activate gcmg-drp
export GCMG_PROJECT_ROOT="$PROJECT_ROOT"

cd "$PROJECT_ROOT"

echo "[1/5] Checking project storage..."
"$PROJECT_ROOT/scripts/storage_guard.sh" "$PROJECT_ROOT"

echo "[2/5] Checking Python and scientific dependencies..."
python - <<'PY'
import numpy
import pandas
import scipy
import sklearn
import torch
import torch_geometric

print("Python dependencies: OK")
print("PyTorch:", torch.__version__)
print("PyG:", torch_geometric.__version__)
PY

echo "[3/5] Auditing corrected five-fold splits..."
python scripts/audit_splits.py

echo "[4/5] Verifying package files and Python syntax..."
python scripts/verify_package.py

echo "[5/5] Checking Bash and Slurm script syntax..."
while IFS= read -r -d '' script; do
  bash -n "$script"
done < <(find "$PROJECT_ROOT" -type f \( -name "*.sh" -o -name "*.sbatch" \) -print0)

echo "Server preflight passed."
echo "Submit the corrected rerun with: bash slurm/submit_pipeline.sh"
