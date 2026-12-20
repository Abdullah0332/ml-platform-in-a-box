"""Data validation that runs before training."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from mlplatform.data import TARGET

MIN_ROWS = 200
MIN_CLASS_SHARE = 0.2
MAX_DUPLICATE_SHARE = 0.01


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [check for check in self.checks if not check.passed]

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": [asdict(check) for check in self.checks]}


class DataValidationError(ValueError):
    def __init__(self, report: ValidationReport):
        self.report = report
        lines = "; ".join(f"{check.name}: {check.detail}" for check in report.failures)
        super().__init__(f"data validation failed: {lines}")


def validate_training_frame(frame: pd.DataFrame, expected_features: list[str]) -> ValidationReport:
    """Check the frame against what the training code assumes about it."""
    checks: list[Check] = []

    missing = sorted(set(expected_features + [TARGET]) - set(frame.columns))
    unexpected = sorted(set(frame.columns) - set(expected_features) - {TARGET})
    checks.append(
        Check(
            "columns",
            not missing and not unexpected,
            f"missing={missing} unexpected={unexpected}",
        )
    )
    if missing:
        # The remaining checks index these columns, so stop here.
        return ValidationReport(checks)

    features = frame[expected_features]

    checks.append(Check("row_count", len(frame) >= MIN_ROWS, f"{len(frame)} rows, need {MIN_ROWS}"))

    non_numeric = [c for c in expected_features if not pd.api.types.is_numeric_dtype(features[c])]
    checks.append(Check("numeric_features", not non_numeric, f"non-numeric={non_numeric}"))
    if non_numeric:
        return ValidationReport(checks)

    values = features.to_numpy(dtype=float)
    n_bad = int((~np.isfinite(values)).sum())
    checks.append(Check("no_missing_values", n_bad == 0, f"{n_bad} NaN or infinite cells"))

    # Every feature is a physical measurement (radius, area, ...), so none can be negative.
    negative = [c for c in expected_features if (features[c] < 0).any()]
    checks.append(Check("non_negative", not negative, f"negative values in {negative}"))

    constant = [c for c in expected_features if features[c].nunique(dropna=True) <= 1]
    checks.append(Check("no_constant_features", not constant, f"constant={constant}"))

    labels = set(frame[TARGET].dropna().unique().tolist())
    checks.append(Check("binary_target", labels == {0, 1}, f"labels={sorted(labels)}"))

    # Reindexing counts an absent class as a share of 0 instead of skipping it.
    shares = frame[TARGET].value_counts(normalize=True).reindex([0, 1], fill_value=0.0)
    minority = float(shares.min())
    checks.append(
        Check(
            "class_balance",
            minority >= MIN_CLASS_SHARE,
            f"minority share {minority:.3f}, need {MIN_CLASS_SHARE}",
        )
    )

    duplicate_share = float(frame.duplicated().mean())
    checks.append(
        Check(
            "duplicates",
            duplicate_share <= MAX_DUPLICATE_SHARE,
            f"duplicate share {duplicate_share:.3f}, limit {MAX_DUPLICATE_SHARE}",
        )
    )

    return ValidationReport(checks)
