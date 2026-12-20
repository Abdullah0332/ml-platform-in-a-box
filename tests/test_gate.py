from mlplatform.config import Settings
from mlplatform.registry import evaluate_gate

SETTINGS = Settings(gate_min_roc_auc=0.95, gate_min_recall=0.90, gate_min_improvement=0.001)


def metrics(auc: float, recall: float) -> dict[str, float]:
    return {"test_roc_auc": auc, "test_recall": recall}


def test_first_model_is_promoted_if_it_passes_the_floors():
    decision = evaluate_gate(metrics(0.97, 0.93), None, SETTINGS)
    assert decision.promote
    assert "no champion" in decision.reasons[0]


def test_floor_on_roc_auc():
    decision = evaluate_gate(metrics(0.94, 0.93), None, SETTINGS)
    assert not decision.promote
    assert "ROC AUC" in decision.reasons[0]


def test_floor_on_recall():
    decision = evaluate_gate(metrics(0.99, 0.85), None, SETTINGS)
    assert not decision.promote
    assert "recall" in decision.reasons[0]


def test_both_floors_are_reported():
    assert len(evaluate_gate(metrics(0.5, 0.5), None, SETTINGS).reasons) == 2


def test_better_model_replaces_champion():
    assert evaluate_gate(metrics(0.985, 0.95), metrics(0.98, 0.95), SETTINGS).promote


def test_equal_model_does_not_replace_champion():
    decision = evaluate_gate(metrics(0.98, 0.95), metrics(0.98, 0.95), SETTINGS)
    assert not decision.promote
    assert "does not beat" in decision.reasons[0]


def test_improvement_below_margin_is_not_enough():
    assert not evaluate_gate(metrics(0.9805, 0.95), metrics(0.98, 0.95), SETTINGS).promote


def test_better_auc_with_worse_recall_is_rejected():
    decision = evaluate_gate(metrics(0.99, 0.92), metrics(0.98, 0.95), SETTINGS)
    assert not decision.promote
    assert "lower than the champion" in decision.reasons[0]
