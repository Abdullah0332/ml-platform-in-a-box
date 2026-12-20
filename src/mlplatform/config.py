"""Runtime settings, read from environment variables with local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass

CHAMPION_ALIAS = "champion"


@dataclass(frozen=True)
class Settings:
    tracking_uri: str = "sqlite:///mlflow.db"
    # Used only when the experiment is first created. None lets MLflow pick the location.
    artifact_root: str | None = None
    experiment_name: str = "breast-cancer"
    model_name: str = "breast-cancer-classifier"

    test_size: float = 0.2
    random_state: int = 42

    gate_min_roc_auc: float = 0.95
    gate_min_recall: float = 0.90
    gate_min_improvement: float = 0.001

    drift_window: int = 500
    drift_min_samples: int = 50

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        d = cls()
        return cls(
            tracking_uri=env.get("MLFLOW_TRACKING_URI", d.tracking_uri),
            artifact_root=env.get("MLP_ARTIFACT_ROOT") or None,
            experiment_name=env.get("MLP_EXPERIMENT_NAME", d.experiment_name),
            model_name=env.get("MLP_MODEL_NAME", d.model_name),
            gate_min_roc_auc=float(env.get("MLP_GATE_MIN_ROC_AUC", d.gate_min_roc_auc)),
            gate_min_recall=float(env.get("MLP_GATE_MIN_RECALL", d.gate_min_recall)),
            gate_min_improvement=float(env.get("MLP_GATE_MIN_IMPROVEMENT", d.gate_min_improvement)),
            drift_window=int(env.get("MLP_DRIFT_WINDOW", d.drift_window)),
            drift_min_samples=int(env.get("MLP_DRIFT_MIN_SAMPLES", d.drift_min_samples)),
        )
