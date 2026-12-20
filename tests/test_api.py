from dataclasses import replace

import mlflow
import pytest
from fastapi.testclient import TestClient

from mlplatform.data import load_dataset, split_dataset
from mlplatform.pipeline import run_pipeline
from mlplatform.serving.app import create_app
from mlplatform.simulate import SHIFTED_FEATURES, scenario_rows, send


@pytest.fixture
def client(trained):
    settings, _ = trained
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def test_rows(trained):
    settings, _ = trained
    return split_dataset(load_dataset(), settings.test_size, settings.random_state).X_test


def test_health_and_model_info(client, trained):
    _, result = trained
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/model").json()
    assert info["version"] == result.model_version
    assert info["run_id"] == result.run_id
    assert len(info["features"]) == 30


def test_predictions_match_the_registered_model(client, trained, test_rows):
    settings, result = trained
    rows = test_rows.head(5)
    response = client.post("/predict", json={"instances": rows.to_dict(orient="records")})
    assert response.status_code == 200
    body = response.json()

    mlflow.set_tracking_uri(settings.tracking_uri)
    model = mlflow.sklearn.load_model(f"models:/{settings.model_name}/{result.model_version}")
    expected = model.predict_proba(rows)[:, 1]
    got = [p["malignant_probability"] for p in body["predictions"]]
    assert got == pytest.approx(expected)
    assert [p["label"] for p in body["predictions"]] == [int(s >= 0.5) for s in expected]
    assert body["model_version"] == result.model_version


def test_feature_order_in_the_request_does_not_matter(client, test_rows):
    row = test_rows.iloc[0].to_dict()
    reversed_row = dict(reversed(list(row.items())))
    a = client.post("/predict", json={"instances": [row]}).json()
    b = client.post("/predict", json={"instances": [reversed_row]}).json()
    assert a["predictions"] == b["predictions"]


def test_missing_and_unknown_features_are_rejected(client, test_rows):
    row = test_rows.iloc[0].to_dict()
    del row["mean_radius"]
    row["shoe_size"] = 43.0
    response = client.post("/predict", json={"instances": [row]})
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "instance": 0,
        "missing": ["mean_radius"],
        "unexpected": ["shoe_size"],
    }


@pytest.mark.parametrize("bad_value", ["abc", None])
def test_non_numeric_values_are_rejected(client, test_rows, bad_value):
    row = test_rows.iloc[0].to_dict() | {"mean_radius": bad_value}
    assert client.post("/predict", json={"instances": [row]}).status_code == 422


def test_empty_request_is_rejected(client):
    assert client.post("/predict", json={"instances": []}).status_code == 422


def test_drift_needs_a_minimum_number_of_rows(client, test_rows):
    send(client, test_rows.head(10))
    report = client.get("/drift").json()
    assert report["status"] == "insufficient_data"
    assert report["n_live"] == 10


def test_unshifted_traffic_is_not_flagged(client, trained):
    settings, _ = trained
    send(client, scenario_rows("baseline", settings, factor=1.3))
    report = client.get("/drift").json()
    assert report["status"] == "ok"
    assert report["n_live"] == 114
    assert len(report["features"]) == 30


def test_shifted_traffic_is_flagged_on_the_shifted_features(client, trained):
    settings, _ = trained
    send(client, scenario_rows("shifted", settings, factor=1.3))
    report = client.get("/drift").json()
    assert report["status"] == "drift"
    flagged = {row["feature"] for row in report["features"] if row["status"] != "ok"}
    assert flagged == set(SHIFTED_FEATURES)


def test_window_keeps_only_the_most_recent_rows(trained, test_rows):
    settings, _ = trained
    with TestClient(create_app(replace(settings, drift_window=60))) as client:
        send(client, test_rows)
        assert client.get("/drift").json()["n_live"] == 60


def test_reload_clears_the_window(client, test_rows):
    send(client, test_rows)
    assert client.post("/model/reload").status_code == 200
    assert client.get("/drift").json()["n_live"] == 0


def test_api_without_a_champion_returns_503_until_one_is_promoted(settings, test_rows):
    row = test_rows.iloc[0].to_dict()
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": False}
        for response in (
            client.post("/predict", json={"instances": [row]}),
            client.get("/model"),
            client.get("/drift"),
            client.post("/model/reload"),
        ):
            assert response.status_code == 503

        # Gradient boosting here also covers saving and loading a tree model through MLflow.
        result = run_pipeline(settings, "gbm")
        assert result.gate.promote

        assert client.post("/model/reload").json()["version"] == result.model_version
        assert client.post("/predict", json={"instances": [row]}).status_code == 200
