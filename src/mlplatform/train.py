"""Model definitions, fitting and evaluation. Nothing here talks to MLflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlplatform.data import Split

CV_FOLDS = 5
MODEL_KINDS = ("logreg", "gbm")


def build_model(kind: str, random_state: int) -> Pipeline:
    if kind == "logreg":
        # Standardised: features span several orders of magnitude (area ~1000, smoothness ~0.1).
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )
    if kind == "gbm":
        return Pipeline(
            [
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=random_state,
                    ),
                )
            ]
        )
    raise ValueError(f"unknown model kind {kind!r}, expected one of {MODEL_KINDS}")


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    scores = model.predict_proba(X)[:, 1]
    labels = (scores >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "recall": float(recall_score(y, labels)),
        "precision": float(precision_score(y, labels)),
        "f1": float(f1_score(y, labels)),
        "accuracy": float(accuracy_score(y, labels)),
    }


@dataclass(frozen=True)
class FitResult:
    model: Pipeline
    params: dict
    cv_roc_auc: float
    test_metrics: dict[str, float]
    # Out-of-fold: in-sample scores would be too confident to serve as the drift reference.
    out_of_fold_scores: np.ndarray


def fit_and_evaluate(kind: str, split: Split, random_state: int) -> FitResult:
    model = build_model(kind, random_state)

    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    out_of_fold = cross_val_predict(
        model, split.X_train, split.y_train, cv=folds, method="predict_proba"
    )[:, 1]

    model.fit(split.X_train, split.y_train)
    classifier = model.named_steps["classifier"]
    return FitResult(
        model=model,
        params={"model_kind": kind, **classifier.get_params()},
        cv_roc_auc=float(roc_auc_score(split.y_train, out_of_fold)),
        test_metrics=evaluate(model, split.X_test, split.y_test),
        out_of_fold_scores=out_of_fold,
    )
