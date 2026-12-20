import numpy as np
import pytest
from mlflow import MlflowClient

import mlplatform.pipeline as pipeline
from mlplatform.config import CHAMPION_ALIAS
from mlplatform.data import load_dataset
from mlplatform.pipeline import DRIFT_REFERENCE_ARTIFACT, VALIDATION_ARTIFACT, run_pipeline
from mlplatform.validation import DataValidationError


def champion_version(settings) -> str:
    champion = MlflowClient(settings.tracking_uri).get_model_version_by_alias(
        settings.model_name, CHAMPION_ALIAS
    )
    return str(champion.version)


def test_first_run_is_logged_registered_and_promoted(trained):
    settings, result = trained
    client = MlflowClient(settings.tracking_uri)

    assert result.gate.promote
    assert result.model_version == "1"
    assert champion_version(settings) == "1"

    run = client.get_run(result.run_id)
    assert run.data.tags["validation"] == "passed"
    assert run.data.params["model_kind"] == "logreg"
    assert run.data.params["n_train"] == "455" and run.data.params["n_test"] == "114"
    assert run.data.metrics["test_roc_auc"] == pytest.approx(result.test_metrics["roc_auc"])
    assert 0.5 < run.data.metrics["cv_roc_auc"] <= 1.0

    artifacts = {item.path for item in client.list_artifacts(result.run_id)}
    assert {VALIDATION_ARTIFACT, DRIFT_REFERENCE_ARTIFACT} <= artifacts

    version = client.get_model_version(settings.model_name, "1")
    assert version.tags["gate.decision"] == "promoted"


def test_identical_retrain_is_rejected_and_champion_stays(settings):
    first = run_pipeline(settings, "logreg")
    second = run_pipeline(settings, "logreg")

    assert first.gate.promote and not second.gate.promote
    assert second.model_version == "2"
    assert champion_version(settings) == "1"

    rejected = MlflowClient(settings.tracking_uri).get_model_version(settings.model_name, "2")
    assert rejected.tags["gate.decision"] == "rejected"
    assert rejected.tags["gate.compared_with"] == "1"
    assert "does not beat" in rejected.tags["gate.reasons"]


def test_invalid_data_stops_before_training(settings, monkeypatch):
    broken = load_dataset()
    broken.loc[:10, "mean_area"] = np.nan
    monkeypatch.setattr(pipeline, "load_dataset", lambda: broken)

    with pytest.raises(DataValidationError, match="no_missing_values"):
        run_pipeline(settings, "logreg")

    client = MlflowClient(settings.tracking_uri)
    assert client.search_registered_models() == []
    experiment = client.get_experiment_by_name(settings.experiment_name)
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FAILED"
    assert run.data.tags["validation"] == "failed"
    assert VALIDATION_ARTIFACT in {item.path for item in client.list_artifacts(run.info.run_id)}
