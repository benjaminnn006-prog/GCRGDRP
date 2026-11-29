from __future__ import annotations

import argparse
import compileall
import csv
import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.project_paths import GDSC_DATA_DIR, PROJECT_ROOT
from shared.splits import audit_all_folds


MANIFEST_PATH = PROJECT_ROOT / "manifests" / "experiments.csv"
REPORT_PATH = PROJECT_ROOT / "manifests" / "verification_report.json"
FILE_MANIFEST_PATH = PROJECT_ROOT / "manifests" / "file_manifest.csv"

REQUIRED_DATA = [
    "RMA_dict.pkl",
    "GRAPH_dict.pkl",
    "MolGNet_dict.pkl",
    "GeneCoExp_dict.pkl",
    "lenient_split_fold_0_dataset.csv",
    "lenient_split_test.csv",
    *[f"lenient_split_fold_{fold}_validation.csv" for fold in range(5)],
]

FORBIDDEN_SOURCE_PATTERNS = {
    "Windows absolute path": re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]"),
    "legacy Dataset path": re.compile(r"\.\.[\\/]+Dataset"),
    "legacy RegGAN path": re.compile(r"\.\.[\\/]+RegGAN_Work"),
    "legacy GeneCoExp path": re.compile(r"\.\.[\\/]+GeneCoExp_Work"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_sources() -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    excluded = {"normalize_server_code.py", "verify_package.py"}
    for path in PROJECT_ROOT.rglob("*.py"):
        if path.name in excluded:
            continue
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            for label, pattern in FORBIDDEN_SOURCE_PATTERNS.items():
                if pattern.search(line):
                    findings.append(
                        {
                            "path": str(path.relative_to(PROJECT_ROOT)),
                            "line": line_number,
                            "issue": label,
                            "text": stripped[:200],
                        }
                    )
    return findings


def verify_entrypoints() -> list[str]:
    missing: list[str] = []
    with MANIFEST_PATH.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            folder = PROJECT_ROOT / row["folder"]
            expected = folder / "code" / row["entrypoint"]
            for path in (expected, folder / "results", folder / "logs", folder / "run.sh"):
                if not path.exists():
                    missing.append(str(path.relative_to(PROJECT_ROOT)))
    return sorted(set(missing))


def write_file_manifest(include_hash: bool) -> None:
    excluded_parts = {"__pycache__", "logs", "results"}
    rows = []
    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file() or any(part in excluded_parts for part in path.parts):
            continue
        if path == FILE_MANIFEST_PATH:
            continue
        rows.append(
            {
                "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path) if include_hash else "",
            }
        )
    with FILE_MANIFEST_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "size_bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hash",
        action="store_true",
        help="Calculate SHA256 for every packaged source/data file.",
    )
    args = parser.parse_args()

    missing_data = [
        str(GDSC_DATA_DIR / name)
        for name in REQUIRED_DATA
        if not (GDSC_DATA_DIR / name).exists()
    ]
    missing_entrypoints = verify_entrypoints()
    path_findings = scan_sources()
    compile_ok = compileall.compile_dir(PROJECT_ROOT, quiet=1)
    split_manifest = audit_all_folds(GDSC_DATA_DIR)
    write_file_manifest(args.hash)

    report = {
        "project_root": str(PROJECT_ROOT),
        "compile_ok": compile_ok,
        "missing_data": missing_data,
        "missing_entrypoints_or_scaffolds": missing_entrypoints,
        "forbidden_path_findings": path_findings,
        "split_manifest": split_manifest.to_dict(orient="records"),
        "file_manifest": str(FILE_MANIFEST_PATH),
        "hashes_included": args.hash,
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if not compile_ok or missing_data or missing_entrypoints or path_findings:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(1)

    print("Package verification passed.")
    print(split_manifest.to_string(index=False))
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
