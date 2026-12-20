"""Holds the loaded champion model and the rolling window of recent inputs."""

from __future__ import annotations

import threading
from collections import deque

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from mlplatform.config import CHAMPION_ALIAS, Settings
from mlplatform.drift import DriftReference, drift_report
from mlplatform.pipeline import DRIFT_REFERENCE_ARTIFACT
from mlplatform.registry import get_champion


class ModelNotLoaded(RuntimeError):
    pass


class ModelService:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._lock = threading.Lock()
        self._model = None
        self._version: str | None = None
        self._run_id: str | None = None
        self._reference: DriftReference | None = None
        # Each entry is one request row: the feature values followed by the score.
        self._window: deque[np.ndarray] = deque(maxlen=settings.drift_window)

    def load(self) -> bool:
        """Load the current champion and its drift reference. Returns False if there is none."""
        settings = self._settings
        mlflow.set_tracking_uri(settings.tracking_uri)
        mlflow.set_registry_uri(settings.tracking_uri)

        champion = get_champion(MlflowClient(settings.tracking_uri), settings.model_name)
        if champion is None:
            return False

        # Pin to the version number so the model and the reference come from the same run
        # even if the alias moves while loading.
        model = mlflow.sklearn.load_model(f"models:/{settings.model_name}/{champion.version}")
        reference = DriftReference.from_dict(
            mlflow.artifacts.load_dict(f"runs:/{champion.run_id}/{DRIFT_REFERENCE_ARTIFACT}")
        )
        with self._lock:
            self._model = model
            self._version = str(champion.version)
            self._run_id = champion.run_id
            self._reference = reference
            # Inputs seen by the previous model were compared with a different reference.
            self._window.clear()
        return True

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def feature_names(self) -> list[str]:
        if self._reference is None:
            raise ModelNotLoaded
        return self._reference.feature_names

    def info(self) -> dict:
        if not self.loaded:
            raise ModelNotLoaded
        return {
            "name": self._settings.model_name,
            "alias": CHAMPION_ALIAS,
            "version": self._version,
            "run_id": self._run_id,
            "features": self.feature_names,
        }

    def predict(self, rows: pd.DataFrame) -> tuple[str, np.ndarray]:
        """Score rows and add them to the drift window. Returns (model version, scores)."""
        with self._lock:
            if self._model is None:
                raise ModelNotLoaded
            model, version = self._model, self._version
        scores = model.predict_proba(rows)[:, 1]
        with self._lock:
            # A reload between the two locked sections clears the window; rows scored
            # by the old model must not be added to the new one.
            if version == self._version:
                self._window.extend(np.column_stack([rows.to_numpy(dtype=float), scores]))
        return version, scores

    def drift(self) -> dict:
        with self._lock:
            if self._reference is None:
                raise ModelNotLoaded
            reference = self._reference
            window = np.array(self._window)
            # Read under the same lock as the window, so a reload cannot pair one
            # model's version with another model's rows.
            version = self._version

        base = {"model_version": version, "window_size": self._settings.drift_window}
        if len(window) < self._settings.drift_min_samples:
            return {
                **base,
                "status": "insufficient_data",
                "n_live": len(window),
                "min_samples": self._settings.drift_min_samples,
            }
        live = pd.DataFrame(window[:, :-1], columns=reference.feature_names)
        return {**base, **drift_report(reference, live, window[:, -1])}
