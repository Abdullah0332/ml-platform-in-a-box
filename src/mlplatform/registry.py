"""Model registry access and the promotion gate for the "champion" alias."""

from __future__ import annotations

from dataclasses import dataclass

from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from mlplatform.config import CHAMPION_ALIAS, Settings

GATE_METRIC = "test_roc_auc"
RECALL_METRIC = "test_recall"


@dataclass(frozen=True)
class GateDecision:
    promote: bool
    reasons: list[str]


def evaluate_gate(
    candidate: dict[str, float], champion: dict[str, float] | None, settings: Settings
) -> GateDecision:
    """Decide whether a candidate may replace the champion: two floors, then a comparison."""
    reasons: list[str] = []
    auc = candidate[GATE_METRIC]
    recall = candidate[RECALL_METRIC]

    if auc < settings.gate_min_roc_auc:
        reasons.append(f"ROC AUC {auc:.4f} is below the floor {settings.gate_min_roc_auc}")
    if recall < settings.gate_min_recall:
        reasons.append(f"recall {recall:.4f} is below the floor {settings.gate_min_recall}")

    if champion is not None:
        required = champion[GATE_METRIC] + settings.gate_min_improvement
        if auc < required:
            reasons.append(
                f"ROC AUC {auc:.4f} does not beat the champion's {champion[GATE_METRIC]:.4f} "
                f"by {settings.gate_min_improvement}"
            )
        # A better AUC must not be bought with more missed malignant cases.
        if recall < champion[RECALL_METRIC]:
            reasons.append(
                f"recall {recall:.4f} is lower than the champion's {champion[RECALL_METRIC]:.4f}"
            )

    if reasons:
        return GateDecision(False, reasons)
    if champion is None:
        return GateDecision(True, ["passes the floors and there is no champion yet"])
    return GateDecision(True, ["passes the floors and beats the champion"])


def get_champion(client: MlflowClient, model_name: str) -> ModelVersion | None:
    try:
        return client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    except MlflowException as error:
        # Raised when the model or the alias does not exist yet (first run).
        if error.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def apply_gate(client: MlflowClient, settings: Settings, version: str) -> GateDecision:
    """Run the gate for one version, tag it with the decision and move the alias if it passes."""
    candidate = client.get_model_version(settings.model_name, version)
    candidate_metrics = client.get_run(candidate.run_id).data.metrics

    champion = get_champion(client, settings.model_name)
    champion_metrics = client.get_run(champion.run_id).data.metrics if champion else None

    decision = evaluate_gate(candidate_metrics, champion_metrics, settings)

    outcome = "promoted" if decision.promote else "rejected"
    client.set_model_version_tag(settings.model_name, version, "gate.decision", outcome)
    client.set_model_version_tag(
        settings.model_name, version, "gate.reasons", "; ".join(decision.reasons)
    )
    if champion is not None:
        client.set_model_version_tag(
            settings.model_name, version, "gate.compared_with", str(champion.version)
        )
    if decision.promote:
        client.set_registered_model_alias(settings.model_name, CHAMPION_ALIAS, version)
    return decision
