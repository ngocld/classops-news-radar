"""Data quality checks run before every training job (fail fast) and in tests/data."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from classops.config import LABELS


@dataclass
class DataReport:
    n_rows: int
    issues: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.issues


def validate_frame(df: pd.DataFrame, *, min_chars: int = 20, max_chars: int = 5000,
                   balance_tolerance: float = 0.10, expect_balanced: bool = True) -> DataReport:
    rep = DataReport(n_rows=len(df))
    if not {"text", "label"} <= set(df.columns):
        rep.issues.append(f"missing columns: {sorted({'text', 'label'} - set(df.columns))}")
        return rep
    if len(df) == 0:
        rep.issues.append("empty dataset")
        return rep
    n_null = int(df["text"].isna().sum() + df["label"].isna().sum())
    if n_null:
        rep.issues.append(f"{n_null} null values")
    bad_labels = sorted(set(df["label"].dropna().astype(int)) - set(range(len(LABELS))))
    if bad_labels:
        rep.issues.append(f"unknown labels: {bad_labels}")
    lengths = df["text"].fillna("").str.len()
    too_short, too_long = int((lengths < min_chars).sum()), int((lengths > max_chars).sum())
    if too_short:
        rep.issues.append(f"{too_short} texts shorter than {min_chars} chars")
    if too_long:
        rep.issues.append(f"{too_long} texts longer than {max_chars} chars")
    dup_conflict = int(df.groupby("text")["label"].nunique().gt(1).sum())
    if dup_conflict:
        rep.issues.append(f"{dup_conflict} duplicated texts with conflicting labels")
    shares = df["label"].value_counts(normalize=True)
    if expect_balanced and len(shares):
        spread = float(shares.max() - shares.min())
        if spread > balance_tolerance:
            rep.issues.append(f"class imbalance: max-min share = {spread:.3f}")
    rep.stats = {
        "rows": len(df),
        "chars_mean": round(float(lengths.mean()), 1),
        "chars_p95": float(lengths.quantile(0.95)),
        "duplicates": int(df["text"].duplicated().sum()),
        "label_share": {(LABELS[int(k)] if 0 <= int(k) < len(LABELS) else str(k)): round(float(v), 4)
                        for k, v in shares.sort_index().items()},
    }
    return rep


def dedupe(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean-text level de-duplication. Removing agency tags makes some items identical:
    drop texts with conflicting labels, exact duplicates, and train items that also occur in test."""
    n0 = len(train)
    conflict = train.groupby("text")["label"].transform("nunique") > 1
    out = train[~conflict]
    n_conflict = int(conflict.sum())
    dup = out["text"].duplicated()
    out = out[~dup]
    in_test = out["text"].isin(set(test["text"]))
    out = out[~in_test].reset_index(drop=True)
    return out, {"rows_before": n0, "removed_conflicting": n_conflict, "removed_duplicates": int(dup.sum()),
                 "removed_test_overlap": int(in_test.sum()), "rows_after": len(out)}


def overlap(train: pd.DataFrame, test: pd.DataFrame) -> int:
    """Number of test texts that also appear in train (leakage)."""
    return len(set(train["text"]) & set(test["text"]))
