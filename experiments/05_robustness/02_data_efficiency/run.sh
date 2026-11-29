#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$EXPERIMENT_DIR"
while [[ ! -f "$PROJECT_DIR/PROJECT_ROOT" ]]; do
  PARENT_DIR="$(dirname "$PROJECT_DIR")"
  if [[ "$PARENT_DIR" == "$PROJECT_DIR" ]]; then
    echo "ERROR: PROJECT_ROOT marker was not found." >&2
    exit 1
  fi
  PROJECT_DIR="$PARENT_DIR"
done

export GCMG_PROJECT_ROOT="${GCMG_PROJECT_ROOT:-$PROJECT_DIR}"
mkdir -p "$EXPERIMENT_DIR/results" "$EXPERIMENT_DIR/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$EXPERIMENT_DIR/logs/robustness_data_efficiency_${STAMP}.log"

cd "$EXPERIMENT_DIR/code"
echo "Project: $GCMG_PROJECT_ROOT"
echo "Experiment: robustness_data_efficiency"
echo "Command: python Run_DataEfficiency_5Fold.py  $*"
python "Run_DataEfficiency_5Fold.py"  "$@" 2>&1 | tee "$LOG_FILE"
