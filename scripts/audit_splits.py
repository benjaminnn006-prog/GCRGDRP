from __future__ import annotations

import sys
from pathlib import Path


ROOT = next(
    path
    for path in Path(__file__).resolve().parents
    if (path / "PROJECT_ROOT").exists()
)
sys.path.insert(0, str(ROOT))

from shared.project_paths import GDSC_DATA_DIR  # noqa: E402
from shared.splits import audit_all_folds  # noqa: E402


def main() -> None:
    manifest = audit_all_folds(GDSC_DATA_DIR)
    output = ROOT / "manifests" / "split_manifest.csv"
    manifest.to_csv(output, index=False)
    print(manifest.to_string(index=False))
    print(f"\nSplit audit passed. Manifest: {output}")


if __name__ == "__main__":
    main()

