"""The training pipeline: validate -> train -> log and register -> promotion gate."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature

from mlplatform.config import Settings
from mlplatform.data import feature_names, load_dataset, split_dataset
from mlplatform.drift import build_reference
from mlplatform.registry import GateDecision, apply_gate
from mlplatform.train import MODEL_KINDS, fit_and_evaluate
from mlplatform.validation import DataValidationError, validate_training_frame

VALIDATION_ARTIFACT = "validation_report.json"
DRIFT_REFERENCE_ARTIFACT = "drift_reference.json"

# MLflow saves scikit-learn models with skops, which refuses the tree type behind gradient
# boosting unless it is trusted. Acceptable because this project only reads its own model files.
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


@dataclass(frozen=True)
class PipelineResult:
    run_id: str
    model_version: str
    cv_roc_auc: float
    test_metrics: dict[str, float]
    gate: GateDecision


def _use_experiment(settings: Settings) -> None:
    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_registry_uri(settings.tracking_uri)
    if mlflow.get_experiment_by_name(settings.experiment_name) is None:
        mlflow.create_experiment(settings.experiment_name, artifact_location=settings.artifact_root)
    mlflow.set_experiment(settings.experiment_name)


def run_pipeline(settings: Settings, model_kind: str) -> PipelineResult:
    _use_experiment(settings)
    frame = load_dataset()
    features = feature_names(frame)

    with mlflow.start_run(run_name=model_kind) as run:
        report = validate_training_frame(frame, features)
        mlflow.log_dict(report.to_dict(), VALIDATION_ARTIFACT)
        mlflow.set_tag("validation", "passed" if report.passed else "failed")
        if not report.passed:
            # The run is kept (marked FAILED) so the report can be inspected.
            raise DataValidationError(report)

        split = split_dataset(frame, settings.test_size, settings.random_state)
        fit = fit_and_evaluate(model_kind, split, settings.random_state)

        mlflow.log_params(
            {
                **fit.params,
                "n_train": len(split.X_train),
                "n_test": len(split.X_test),
                "split_seed": settings.random_state,
            }
        )
        mlflow.log_metric("cv_roc_auc", fit.cv_roc_auc)
        mlflow.log_metrics({f"test_{name}": value for name, value in fit.test_metrics.items()})

        reference = build_reference(split.X_train, fit.out_of_fold_scores)
        mlflow.log_dict(reference.to_dict(), DRIFT_REFERENCE_ARTIFACT)

        model_info = mlflow.sklearn.log_model(
            fit.model,
            name="model",
            signature=infer_signature(split.X_train, fit.model.predict_proba(split.X_train)[:, 1]),
            input_example=split.X_train.head(2),
            registered_model_name=settings.model_name,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        version = str(model_info.registered_model_version)

    gate = apply_gate(MlflowClient(settings.tracking_uri), settings, version)
    return PipelineResult(
        run_id=run.info.run_id,
        model_version=version,
        cv_roc_auc=fit.cv_roc_auc,
        test_metrics=fit.test_metrics,
        gate=gate,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODEL_KINDS, default="logreg")
    args = parser.parse_args()

    result = run_pipeline(Settings.from_env(), args.model)
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
