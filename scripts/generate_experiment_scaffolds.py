from __future__ import annotations

import csv
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests" / "experiments.csv"


RUN_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
PROJECT_DIR="$EXPERIMENT_DIR"
while [[ ! -f "$PROJECT_DIR/PROJECT_ROOT" ]]; do
  PARENT_DIR="$(dirname "$PROJECT_DIR")"
  if [[ "$PARENT_DIR" == "$PROJECT_DIR" ]]; then
    echo "ERROR: PROJECT_ROOT marker was not found." >&2
    exit 1
  fi
  PROJECT_DIR="$PARENT_DIR"
done

export GCMG_PROJECT_ROOT="${{GCMG_PROJECT_ROOT:-$PROJECT_DIR}}"
mkdir -p "$EXPERIMENT_DIR/results" "$EXPERIMENT_DIR/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$EXPERIMENT_DIR/logs/{experiment_id}_${{STAMP}}.log"

cd "$EXPERIMENT_DIR/code"
echo "Project: $GCMG_PROJECT_ROOT"
echo "Experiment: {experiment_id}"
echo "Command: python {entrypoint} {default_args} $*"
python "{entrypoint}" {default_args} "$@" 2>&1 | tee "$LOG_FILE"
"""


README_TEMPLATE = """# {model}

- Experiment ID: `{experiment_id}`
- Group: `{group}`
- Entrypoint: `code/{entrypoint}`
- Default arguments: `{default_args_display}`
- GPU required: `{gpu}`
- Dependencies: `{dependencies}`
- Expected summary: `results/**/{summary_pattern}`
- Publication rerun: `{publication_required}`

## Run

```bash
cd "$GCMG_PROJECT_ROOT/{folder}"
bash run.sh{example_args}
```

The script writes checkpoints and tables under `results/`. Terminal output is
captured under `logs/`. Do not copy old result files into this directory before
the corrected rerun has completed.

## Notes

{notes}
"""

RESULTS_README = """# Results

This directory is reserved for outputs produced by the corrected server rerun.
Do not place legacy result files here. Each training script creates a
timestamped run directory under this folder.
"""

LOGS_README = """# Logs

The experiment wrapper writes one timestamped terminal log to this directory
for every invocation.
"""


def main() -> None:
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8-sig")))
    written: set[Path] = set()
    for row in rows:
        folder = ROOT / row["folder"]
        code_dir = folder / "code"
        entrypoint = row["entrypoint"]
        if not code_dir.exists() or not (code_dir / entrypoint).exists():
            raise FileNotFoundError(f"Missing entrypoint: {code_dir / entrypoint}")

        (folder / "results").mkdir(parents=True, exist_ok=True)
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        (folder / "results" / "README.md").write_text(
            RESULTS_README, encoding="utf-8", newline="\n"
        )
        (folder / "logs" / "README.md").write_text(
            LOGS_README, encoding="utf-8", newline="\n"
        )

        # The single-query folder has two manifest rows. Its wrapper forwards
        # explicit CLI arguments, so one shared run.sh is sufficient.
        run_path = folder / "run.sh"
        default_args = row["default_args"].strip()
        # The single-query script requires an explicit mode. Keeping that
        # argument out of the shared wrapper allows both modes to use run.sh.
        is_single_query = folder.name == "04_single_query"
        run_default_args = "" if is_single_query else default_args
        if folder not in written:
            run_path.write_text(
                RUN_TEMPLATE.format(
                    experiment_id=row["id"],
                    entrypoint=entrypoint,
                    default_args=run_default_args,
                ),
                encoding="utf-8",
                newline="\n",
            )
            try:
                os.chmod(run_path, 0o755)
            except OSError:
                pass
            written.add(folder)

        readme_name = "README.md"
        if folder.name == "04_single_query":
            readme_name = f"README_{row['id']}.md"
        example_args = f" {default_args}" if default_args else ""
        (folder / readme_name).write_text(
            README_TEMPLATE.format(
                model=row["model"],
                experiment_id=row["id"],
                group=row["group"],
                entrypoint=entrypoint,
                default_args_display=default_args or "(none)",
                gpu=row["gpu"],
                dependencies=row["depends_on"] or "(none)",
                summary_pattern=row["summary_pattern"],
                publication_required=row["publication_required"],
                folder=row["folder"].replace("\\", "/"),
                example_args=example_args,
                notes=row["notes"],
            ),
            encoding="utf-8",
            newline="\n",
        )

    print(f"Generated wrappers and READMEs for {len(rows)} manifest rows.")


if __name__ == "__main__":
    main()
