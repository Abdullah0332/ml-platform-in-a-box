"""Loading and splitting the Breast Cancer Wisconsin set that ships with scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

TARGET = "malignant"


@dataclass(frozen=True)
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataset() -> pd.DataFrame:
    """Return the 569 rows with snake_case feature names and a target where 1 means malignant."""
    bunch = load_breast_cancer(as_frame=True)
    frame = bunch.data.rename(columns=lambda name: name.replace(" ", "_"))
    # scikit-learn encodes benign as 1; flipped so that recall counts malignant cases caught.
    frame[TARGET] = 1 - bunch.target
    return frame


def feature_names(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column != TARGET]


def split_dataset(frame: pd.DataFrame, test_size: float, random_state: int) -> Split:
    """Stratified split with a fixed seed, so every run is scored on the same test rows."""
    X = frame[feature_names(frame)]
    y = frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return Split(X_train, X_test, y_train, y_test)
