from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

# Must be set before mlflow is imported anywhere.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlplatform.config import Settings  # noqa: E402
from mlplatform.pipeline import PipelineResult, run_pipeline  # noqa: E402


def isolated_settings(directory: Path, **overrides) -> Settings:
    """Settings that keep the MLflow database and artifacts inside a temp directory."""
    base = Settings(
        tracking_uri=f"sqlite:///{directory / 'mlflow.db'}",
        artifact_root=(directory / "artifacts").as_uri(),
    )
    return replace(base, **overrides)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """An empty registry for tests that change registry state."""
    return isolated_settings(tmp_path)


@pytest.fixture(scope="session")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, PipelineResult]:
    """A registry with one promoted logistic regression. Shared, so treat it as read-only."""
    settings = isolated_settings(tmp_path_factory.mktemp("registry"))
    return settings, run_pipeline(settings, "logreg")
