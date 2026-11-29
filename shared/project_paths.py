from __future__ import annotations

import os
from pathlib import Path


def find_project_root(start: str | Path | None = None) -> Path:
    """Find the package root using an override or the PROJECT_ROOT marker."""
    override = os.environ.get("GCMG_PROJECT_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
        if not (root / "PROJECT_ROOT").exists():
            raise FileNotFoundError(
                f"GCMG_PROJECT_ROOT does not contain the PROJECT_ROOT marker: {root}"
            )
        return root

    current = Path(start or __file__).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "PROJECT_ROOT").exists():
            return candidate
    raise FileNotFoundError("Could not locate the GCMG-DRP package root.")


PROJECT_ROOT = find_project_root()
GDSC_DATA_DIR = PROJECT_ROOT / "data" / "gdsc"
CCLE_DATA_DIR = PROJECT_ROOT / "data" / "ccle"
PRETRAIN_PATH = PROJECT_ROOT / "artifacts" / "expression_encoder" / "PreTrain.pkl"

MAIN_BASELINE_RESULTS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "01_main"
    / "01_gene_coexpression_baseline"
    / "results"
)
MAIN_GCMG_RESULTS_DIR = (
    PROJECT_ROOT / "experiments" / "01_main" / "02_gcmg_drp" / "results"
)


def experiment_dir(code_file: str | Path) -> Path:
    """Return the experiment folder that contains code/, results/, and logs/."""
    path = Path(code_file).resolve()
    if path.parent.name != "code":
        raise ValueError(f"Expected a file inside a code directory: {path}")
    return path.parent.parent


def experiment_results_dir(code_file: str | Path) -> Path:
    result_dir = experiment_dir(code_file) / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def experiment_logs_dir(code_file: str | Path) -> Path:
    log_dir = experiment_dir(code_file) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def resolve_latest_run(
    results_root: str | Path,
    required_pattern: str,
    env_var: str | None = None,
) -> Path:
    """Resolve a completed run, preferring an explicit environment override."""
    if env_var and os.environ.get(env_var):
        selected = Path(os.environ[env_var]).expanduser().resolve()
        if not selected.exists():
            raise FileNotFoundError(f"{env_var} points to a missing path: {selected}")
        return selected

    root = Path(results_root).resolve()
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir() and list(path.glob(required_pattern))
    ] if root.exists() else []
    if not candidates:
        override_hint = f" or set {env_var}" if env_var else ""
        raise FileNotFoundError(
            f"No completed run matching {required_pattern!r} was found in {root}"
            f"{override_hint}."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)

