from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

BOOTSTRAP = """# ---- Task1_Server shared paths and corrected split loader ----
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = next(
    _path
    for _path in _Path(__file__).resolve().parents
    if (_path / "PROJECT_ROOT").exists()
)
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from shared.project_paths import (
    CCLE_DATA_DIR,
    GDSC_DATA_DIR,
    MAIN_BASELINE_RESULTS_DIR,
    MAIN_GCMG_RESULTS_DIR,
    PRETRAIN_PATH,
    experiment_results_dir,
    resolve_latest_run,
)
from shared.splits import load_fold_dataframes
# ----------------------------------------------------------------

"""


def training_scripts() -> list[Path]:
    return [
        path
        for path in (ROOT / "experiments").rglob("*.py")
        if path.name.startswith(("Train_", "Run_", "Test_"))
        and "07_analysis" not in path.parts
    ]


def add_bootstrap(text: str) -> str:
    if "Task1_Server shared paths" in text:
        return text
    return BOOTSTRAP + text


def replace_path_assignments(text: str, path: Path) -> str:
    text = re.sub(
        r"(?m)^(?P<i>\s*)DATASET_DIR\s*=.*$",
        r"\g<i>DATASET_DIR = str(GDSC_DATA_DIR)",
        text,
    )
    text = re.sub(
        r"(?m)^(?P<i>\s*)PRETRAIN_PATH\s*=.*$",
        r"\g<i>PRETRAIN_PATH = str(PRETRAIN_PATH)",
        text,
    )
    text = re.sub(
        r"(?m)^(?P<i>\s*)pretrain_path\s*=\s*['\"].*PreTrain\.pkl['\"]\s*$",
        r"\g<i>pretrain_path = str(PRETRAIN_PATH)",
        text,
    )

    result_line = re.compile(r"(?m)^(?P<i>\s*)RESULT_DIR\s*=\s*(?P<expr>.*)$")

    def result_replacement(match: re.Match[str]) -> str:
        expression = match.group("expr")
        timestamp_match = re.search(r"(f?[\"']Run_[^\"']+[\"'])", expression)
        run_name = timestamp_match.group(1) if timestamp_match else "f'Run_{TIMESTAMP}'"
        return (
            f"{match.group('i')}RESULT_DIR = str("
            f"experiment_results_dir(__file__) / {run_name})"
        )

    text = result_line.sub(result_replacement, text)
    text = re.sub(
        r"(?m)^(?P<i>\s*)result_dir\s*=\s*os\.path\.join\(BASE_DIR,\s*[\"']Results[\"'],\s*(?P<run>.+)\)$",
        r"\g<i>result_dir = str(experiment_results_dir(__file__) / \g<run>)",
        text,
    )
    return text


def replace_split_block(text: str) -> str:
    pattern = re.compile(
        r"(?ms)^(?P<i>[ \t]*)path_train_0\s*=.*?"
        r"^(?P=i)df_train_current\s*=\s*df_pool\.iloc\[train_indices\]\s*$"
    )
    return pattern.sub(
        lambda match: (
            f"{match.group('i')}df_train_current, df_val_current, df_test = "
            f"load_fold_dataframes(DATASET_DIR, fold_num)"
        ),
        text,
    )


def replace_baseline_resolution(text: str) -> str:
    replacement = (
        "BASELINE_DIR = str(resolve_latest_run("
        "MAIN_BASELINE_RESULTS_DIR, 'Best_Model_Fold*.pkl', "
        "env_var='GENECOEXP_BASELINE_DIR'))"
    )
    text = re.sub(
        r"(?m)^BASELINE_DIR\s*=\s*r?[\"'][A-Za-z]:\\.*$",
        replacement,
        text,
    )
    text = text.replace("BASELINE_DIR = resolve_baseline_dir()", replacement)
    return text


def special_cases(text: str, path: Path) -> str:
    if path.name == "Train_Sparsity.py":
        text = re.sub(
            r"(?ms)^train_csv_path\s*=.*?^df_test_full\s*=\s*pd\.read_csv\(test_csv_path\)\s*$",
            "df_train_full, _, df_test_full = load_fold_dataframes(GDSC_DATA_DIR, 0)",
            text,
        )
        text = text.replace(
            "save_path = os.path.join(os.path.dirname(__file__), 'Robustness_Results_New.csv')",
            "save_path = str(experiment_results_dir(__file__) / 'Robustness_Results_New.csv')",
        )

    if path.name == "Test_Perturbation.py":
        text = re.sub(
            r"(?m)^REGGAN_DIR\s*=.*$",
            "REGGAN_DIR = str(resolve_latest_run(MAIN_GCMG_RESULTS_DIR, "
            "'Best_RegGAN_Fold*.pkl', env_var='GCMG_REGGAN_DIR'))",
            text,
        )
        text = re.sub(
            r"(?m)^BASELINE_DIR\s*=.*$",
            "BASELINE_DIR = str(resolve_latest_run(MAIN_BASELINE_RESULTS_DIR, "
            "'Best_Model_Fold*.pkl', env_var='GENECOEXP_BASELINE_DIR'))",
            text,
        )
        text = re.sub(
            r"(?m)^SAVE_CSV_PATH\s*=.*$",
            "SAVE_CSV_PATH = str(experiment_results_dir(__file__) / "
            "'Robustness_Results_Final.csv')",
            text,
        )

    if path.name == "Run_CCLE_Validation_Aligned_5Fold.py":
        text = re.sub(
            r"(?m)^CCLE_EXP_PATH\s*=.*$",
            "CCLE_EXP_PATH = str(CCLE_DATA_DIR / 'CCLE_Expression.csv')",
            text,
        )
        text = re.sub(
            r"(?m)^CCLE_IC50_PATH\s*=.*$",
            "CCLE_IC50_PATH = str(CCLE_DATA_DIR / 'CCLE_IC50.csv')",
            text,
        )
        text = re.sub(
            r"(?m)^GENE_LIST_PATH\s*=.*$",
            "GENE_LIST_PATH = str(GDSC_DATA_DIR / 'gene_list_sel.txt')",
            text,
        )
        for variable, filename in (
            ("GRAPH_DICT_PATH", "GRAPH_dict.pkl"),
            ("MOLGNET_DICT_PATH", "MolGNet_dict.pkl"),
            ("GENECOEXP_DICT_PATH", "GeneCoExp_dict.pkl"),
        ):
            text = re.sub(
                rf"(?m)^{variable}\s*=.*$",
                f"{variable} = str(GDSC_DATA_DIR / '{filename}')",
                text,
            )
        text = re.sub(
            r"(?m)^REGGAN_RESULT_DIR\s*=.*$",
            "REGGAN_RESULT_DIR = str(resolve_latest_run(MAIN_GCMG_RESULTS_DIR, "
            "'Best_RegGAN_Fold*.pkl', env_var='GCMG_REGGAN_DIR'))",
            text,
        )
        text = re.sub(
            r"(?m)^BASELINE_RESULT_DIR\s*=.*$",
            "BASELINE_RESULT_DIR = str(resolve_latest_run("
            "MAIN_BASELINE_RESULTS_DIR, 'Best_Model_Fold*.pkl', "
            "env_var='GENECOEXP_BASELINE_DIR'))",
            text,
        )
        text = re.sub(
            r"(?m)^OUT_DIR\s*=.*$",
            "OUT_DIR = str(experiment_results_dir(__file__) / "
            "f'Run_CCLE_Aligned_5Fold_{TIMESTAMP}')",
            text,
        )

    return text


def normalize(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    text = add_bootstrap(text)
    text = replace_path_assignments(text, path)
    text = replace_split_block(text)
    text = replace_baseline_resolution(text)
    text = special_cases(text, path)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    scripts = training_scripts()
    for path in scripts:
        normalize(path)
        print(path.relative_to(ROOT))
    print(f"Normalized {len(scripts)} experiment entry scripts.")


if __name__ == "__main__":
    main()

