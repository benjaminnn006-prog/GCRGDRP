"""Verify that all GeneCoExp checkpoints can warm-start GCMG-DRP.

Run from the project root with the gcmg-drp conda environment activated.
This check uses CPU only and does not start model training.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.project_paths import GDSC_DATA_DIR, MAIN_BASELINE_RESULTS_DIR, resolve_latest_run


GCMG_CODE_DIR = PROJECT_ROOT / "experiments" / "01_main" / "02_gcmg_drp" / "code"
BASELINE_CODE_DIR = PROJECT_ROOT / "experiments" / "01_main" / "01_gene_coexpression_baseline" / "code"


def main() -> None:
    sys.path.insert(0, str(GCMG_CODE_DIR))
    from Model_RegGAN import Generator
    from Model_DAE import Encoder

    # Baseline checkpoints contain Model.Predictor, so this module must be
    # importable before joblib deserializes the saved objects.
    sys.path.insert(0, str(BASELINE_CODE_DIR))
    importlib.import_module("Model")

    rma_dict = joblib.load(GDSC_DATA_DIR / "RMA_dict.pkl")
    gene_dim = len(next(iter(rma_dict.values())))
    baseline_dir = resolve_latest_run(MAIN_BASELINE_RESULTS_DIR, "Best_Model_Fold*.pkl")

    print(f"Baseline run: {baseline_dir}")
    print(f"Gene dimension: {gene_dim}")
    for fold in range(5):
        checkpoint_path = baseline_dir / f"Best_Model_Fold{fold}.pkl"
        checkpoint = joblib.load(checkpoint_path)
        if not isinstance(checkpoint, tuple) or len(checkpoint) < 3:
            raise ValueError(f"Invalid GeneCoExp checkpoint: {checkpoint_path}")

        generator = Generator(None, None, 3, [256, 128, 1, 1, 1, 1], 0.3)
        encoder = Encoder(gene_dim)
        generator.load_state_dict(checkpoint[1].state_dict(), strict=True)
        encoder.load_state_dict(checkpoint[2].state_dict(), strict=True)
        print(f"Fold {fold}: checkpoint load and state-dict compatibility passed.")

    print("All five GeneCoExp checkpoints are compatible with GCMG warm-starting.")


if __name__ == "__main__":
    main()
