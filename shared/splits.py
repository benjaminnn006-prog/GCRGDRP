from __future__ import annotations

from pathlib import Path

import pandas as pd


FULL_DATA_FILE = "lenient_split_fold_0_dataset.csv"
VALIDATION_FILE = "lenient_split_fold_{fold}_validation.csv"
TEST_FILE = "lenient_split_test.csv"


def _pair_index(frame: pd.DataFrame) -> pd.MultiIndex:
    if frame.shape[1] < 3:
        raise ValueError("Each split file must contain cell, drug, and response columns.")
    return pd.MultiIndex.from_frame(frame.iloc[:, :2].astype(str))


def _assert_unique_pairs(frame: pd.DataFrame, name: str) -> None:
    duplicate_count = int(_pair_index(frame).duplicated().sum())
    if duplicate_count:
        raise ValueError(f"{name} contains {duplicate_count} duplicated cell-drug pairs.")


def load_fold_dataframes(
    dataset_dir: str | Path,
    fold: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build one corrected pairwise split from the full data, validation, and test."""
    if fold not in range(5):
        raise ValueError(f"Fold must be in 0..4, received {fold}.")

    root = Path(dataset_dir)
    full = pd.read_csv(root / FULL_DATA_FILE)
    validation = pd.read_csv(root / VALIDATION_FILE.format(fold=fold))
    test = pd.read_csv(root / TEST_FILE)

    _assert_unique_pairs(full, "Full data")
    _assert_unique_pairs(validation, f"Fold {fold} validation")
    _assert_unique_pairs(test, "Test data")

    full_pairs = _pair_index(full)
    validation_pairs = _pair_index(validation)
    test_pairs = _pair_index(test)

    if len(validation_pairs.intersection(test_pairs)):
        raise ValueError(f"Fold {fold} validation overlaps the test set.")
    if len(validation_pairs.difference(full_pairs)):
        raise ValueError(f"Fold {fold} validation contains pairs outside the full data.")
    if len(test_pairs.difference(full_pairs)):
        raise ValueError("The test set contains pairs outside the full data.")

    excluded_pairs = validation_pairs.union(test_pairs)
    train = full.loc[~full_pairs.isin(excluded_pairs)].copy()
    train_pairs = _pair_index(train)

    if len(train_pairs.intersection(validation_pairs)):
        raise ValueError(f"Fold {fold} training overlaps validation.")
    if len(train_pairs.intersection(test_pairs)):
        raise ValueError(f"Fold {fold} training overlaps test.")
    if len(train_pairs.union(validation_pairs).union(test_pairs)) != len(full_pairs):
        raise ValueError(f"Fold {fold} does not reconstruct the full pair set.")

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def audit_all_folds(dataset_dir: str | Path) -> pd.DataFrame:
    """Audit all five folds and return a compact split manifest."""
    root = Path(dataset_dir)
    full = pd.read_csv(root / FULL_DATA_FILE)
    test = pd.read_csv(root / TEST_FILE)
    full_pairs = _pair_index(full)
    test_pairs = _pair_index(test)

    validation_sets: list[pd.MultiIndex] = []
    rows: list[dict[str, int]] = []
    for fold in range(5):
        train, validation, fold_test = load_fold_dataframes(root, fold)
        validation_sets.append(_pair_index(validation))
        rows.append(
            {
                "fold": fold,
                "train_pairs": len(train),
                "validation_pairs": len(validation),
                "test_pairs": len(fold_test),
                "full_pairs": len(full),
            }
        )

    for left in range(5):
        for right in range(left + 1, 5):
            overlap = len(validation_sets[left].intersection(validation_sets[right]))
            if overlap:
                raise ValueError(
                    f"Validation folds {left} and {right} overlap by {overlap} pairs."
                )

    validation_union = validation_sets[0]
    for validation_pairs in validation_sets[1:]:
        validation_union = validation_union.union(validation_pairs)
    development_pairs = full_pairs.difference(test_pairs)
    if len(validation_union.symmetric_difference(development_pairs)):
        raise ValueError("The five validation folds do not cover full data minus test.")

    return pd.DataFrame(rows)

