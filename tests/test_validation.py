import numpy as np
import pandas as pd
import pytest

from mlplatform.data import TARGET, feature_names, load_dataset
from mlplatform.validation import validate_training_frame


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return load_dataset()


def failed(frame: pd.DataFrame, features: list[str]) -> set[str]:
    return {check.name for check in validate_training_frame(frame, features).failures}


def test_bundled_dataset_passes(frame):
    report = validate_training_frame(frame, feature_names(frame))
    assert report.passed, report.failures
    assert frame.shape == (569, 31)


def test_target_is_one_for_malignant(frame):
    # 212 of the 569 cases in the dataset are malignant.
    assert int(frame[TARGET].sum()) == 212


def test_missing_column_stops_early(frame):
    features = feature_names(frame)
    report = validate_training_frame(frame.drop(columns=["mean_radius"]), features)
    assert [check.name for check in report.checks] == ["columns"]
    assert "mean_radius" in report.checks[0].detail


def test_unexpected_column(frame):
    assert failed(frame.assign(patient_id=1), feature_names(frame)) == {"columns"}


def test_nan_and_infinity(frame):
    broken = frame.copy()
    broken.loc[0, "mean_area"] = np.nan
    broken.loc[1, "mean_area"] = np.inf
    assert failed(broken, feature_names(frame)) == {"no_missing_values"}


def test_negative_measurement(frame):
    broken = frame.copy()
    broken.loc[0, "mean_radius"] = -1.0
    assert failed(broken, feature_names(frame)) == {"non_negative"}


def test_non_numeric_feature(frame):
    broken = frame.astype({"mean_radius": object})
    broken.loc[0, "mean_radius"] = "n/a"
    assert "numeric_features" in failed(broken, feature_names(frame))


def test_constant_feature(frame):
    assert failed(frame.assign(mean_radius=1.0), feature_names(frame)) == {"no_constant_features"}


def test_too_few_rows(frame):
    assert "row_count" in failed(frame.head(100), feature_names(frame))


def test_single_class(frame):
    only_benign = frame[frame[TARGET] == 0]
    assert {"binary_target", "class_balance"} <= failed(only_benign, feature_names(frame))


def test_class_imbalance(frame):
    skewed = pd.concat([frame[frame[TARGET] == 0], frame[frame[TARGET] == 1].head(20)])
    assert failed(skewed, feature_names(frame)) == {"class_balance"}


def test_duplicates(frame):
    doubled = pd.concat([frame, frame.head(50)])
    assert failed(doubled, feature_names(frame)) == {"duplicates"}
