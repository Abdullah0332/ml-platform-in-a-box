"""Drift detection with the Population Stability Index (PSI) and a sampling-noise threshold."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2

N_BINS = 10
PSI_WARN = 0.1
PSI_DRIFT = 0.25
# Empty bins would give ln(0) or a division by zero, so shares are floored at this value.
EPSILON = 1e-4

OK, WARN, DRIFT = "ok", "warn", "drift"
_SEVERITY = {OK: 0, WARN: 1, DRIFT: 2}


@dataclass(frozen=True)
class ReferenceBins:
    """Interior bin edges and reference shares for one variable; the end bins are open-ended."""

    edges: list[float]
    expected: list[float]

    @property
    def n_bins(self) -> int:
        return len(self.expected)


def bin_shares(values: np.ndarray, edges: list[float]) -> np.ndarray:
    index = np.searchsorted(np.asarray(edges, dtype=float), values, side="left")
    counts = np.bincount(index, minlength=len(edges) + 1)
    return counts / counts.sum()


def fit_reference_bins(values: np.ndarray, n_bins: int = N_BINS) -> ReferenceBins:
    ordered = np.sort(np.asarray(values, dtype=float))
    n = len(ordered)
    # Edge k is the smallest observed value with at least k/n_bins of the rows at or below it.
    # Integer arithmetic avoids float round-off picking the neighbouring row.
    positions = [-(-k * n // n_bins) - 1 for k in range(1, n_bins)]
    # Heavily tied data repeats edges; duplicates would create empty bins.
    edges = np.unique(ordered[positions]).tolist()
    return ReferenceBins(edges=edges, expected=bin_shares(ordered, edges).tolist())


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPSILON, None)
    a = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    return float(np.sum((a - e) * np.log(a / e)))


def noise_threshold(n_reference: int, n_live: int, n_bins: int, quantile: float = 0.99) -> float:
    """PSI level that two samples from one distribution exceed with probability 1 - quantile."""
    if n_bins < 2:
        return float("inf")
    # With no drift, PSI / (1/n_reference + 1/n_live) is roughly chi-square with n_bins - 1 df.
    return float(chi2.ppf(quantile, n_bins - 1) * (1 / n_reference + 1 / n_live))


def classify(value: float, noise: float) -> str:
    if value <= noise:
        return OK
    if value >= PSI_DRIFT:
        return DRIFT
    if value >= PSI_WARN:
        return WARN
    return OK


@dataclass(frozen=True)
class DriftReference:
    """Everything the serving side needs to compare live traffic with training data."""

    n_rows: int
    feature_names: list[str]
    features: dict[str, ReferenceBins]
    score: ReferenceBins

    def to_dict(self) -> dict:
        return {
            "n_rows": self.n_rows,
            "feature_names": self.feature_names,
            "features": {
                name: {"edges": bins.edges, "expected": bins.expected}
                for name, bins in self.features.items()
            },
            "score": {"edges": self.score.edges, "expected": self.score.expected},
        }

    @classmethod
    def from_dict(cls, payload: dict) -> DriftReference:
        return cls(
            n_rows=payload["n_rows"],
            feature_names=payload["feature_names"],
            features={name: ReferenceBins(**bins) for name, bins in payload["features"].items()},
            score=ReferenceBins(**payload["score"]),
        )


def build_reference(X_train: pd.DataFrame, out_of_fold_scores: np.ndarray) -> DriftReference:
    return DriftReference(
        n_rows=len(X_train),
        feature_names=list(X_train.columns),
        features={name: fit_reference_bins(X_train[name].to_numpy()) for name in X_train.columns},
        score=fit_reference_bins(out_of_fold_scores),
    )


def _compare(bins: ReferenceBins, live: np.ndarray, n_reference: int) -> dict:
    value = psi(np.asarray(bins.expected), bin_shares(live, bins.edges))
    noise = noise_threshold(n_reference, len(live), bins.n_bins)
    return {
        "psi": round(value, 4),
        "noise_threshold": round(noise, 4),
        "status": classify(value, noise),
    }


def drift_report(
    reference: DriftReference, live_features: pd.DataFrame, live_scores: np.ndarray
) -> dict:
    """PSI per feature and for the model score, worst feature first."""
    features = [
        {
            "feature": name,
            **_compare(reference.features[name], live_features[name].to_numpy(), reference.n_rows),
        }
        for name in reference.feature_names
    ]
    features.sort(key=lambda row: row["psi"], reverse=True)
    score = _compare(reference.score, np.asarray(live_scores, dtype=float), reference.n_rows)

    worst = max([row["status"] for row in features] + [score["status"]], key=_SEVERITY.get)
    return {
        "status": worst,
        "n_live": len(live_features),
        "n_reference": reference.n_rows,
        "score": score,
        "features": features,
    }
