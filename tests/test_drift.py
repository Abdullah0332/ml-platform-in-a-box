import math

import numpy as np
import pandas as pd
import pytest

from mlplatform.drift import (
    DriftReference,
    bin_shares,
    build_reference,
    classify,
    drift_report,
    fit_reference_bins,
    noise_threshold,
    psi,
)


def test_psi_is_zero_for_identical_distributions():
    shares = np.array([0.2, 0.3, 0.5])
    assert psi(shares, shares) == 0.0


def test_psi_matches_hand_calculation():
    expected = np.array([0.5, 0.5])
    actual = np.array([0.8, 0.2])
    by_hand = 0.3 * math.log(0.8 / 0.5) + (-0.3) * math.log(0.2 / 0.5)
    assert psi(expected, actual) == pytest.approx(by_hand)


def test_psi_is_symmetric():
    a, b = np.array([0.1, 0.4, 0.5]), np.array([0.3, 0.3, 0.4])
    assert psi(a, b) == pytest.approx(psi(b, a))


def test_psi_is_finite_when_a_bin_is_empty():
    value = psi(np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5]))
    assert math.isfinite(value) and value > 1


def test_reference_bins_are_deciles():
    bins = fit_reference_bins(np.arange(1000, dtype=float))
    assert len(bins.edges) == 9
    assert bins.expected == pytest.approx([0.1] * 10)


def test_values_outside_training_range_fall_in_the_end_bins():
    bins = fit_reference_bins(np.arange(1000, dtype=float))
    shares = bin_shares(np.array([-50.0, 5000.0, 5001.0]), bins.edges)
    assert shares[0] == pytest.approx(1 / 3)
    assert shares[-1] == pytest.approx(2 / 3)
    assert shares[1:-1].sum() == 0


def test_tied_values_do_not_create_duplicate_edges():
    # 70% zeros: the first seven deciles are all 0.
    values = np.concatenate([np.zeros(700), np.linspace(1, 2, 300)])
    bins = fit_reference_bins(values)
    assert len(set(bins.edges)) == len(bins.edges) == 3
    assert bins.expected[0] == pytest.approx(0.7)
    assert sum(bins.expected) == pytest.approx(1.0)


def test_noise_threshold_holds_in_simulation():
    """Draw both samples from one distribution many times and check the chi-square claim."""
    rng = np.random.default_rng(0)
    n_reference, n_live, trials = 455, 114, 2000
    values = []
    for _ in range(trials):
        bins = fit_reference_bins(rng.normal(size=n_reference))
        live = rng.normal(size=n_live)
        values.append(psi(np.asarray(bins.expected), bin_shares(live, bins.edges)))
    values = np.array(values)

    threshold = noise_threshold(n_reference, n_live, n_bins=10)
    # 1% of no-drift samples should exceed the threshold; allow generous slack.
    assert (values > threshold).mean() < 0.04
    assert (values > 0.1).mean() > 0.2
    assert values.mean() == pytest.approx(9 * (1 / n_reference + 1 / n_live), rel=0.2)


def test_noise_threshold_shrinks_with_sample_size():
    assert noise_threshold(10_000, 10_000, 10) < 0.01 < noise_threshold(455, 114, 10)


@pytest.mark.parametrize(
    ("value", "noise", "expected"),
    [
        (0.05, 0.01, "ok"),
        (0.15, 0.01, "warn"),
        (0.30, 0.01, "drift"),
        # Above the conventional cut-offs but within sampling noise.
        (0.15, 0.24, "ok"),
        (0.24, 0.24, "ok"),
        # Noise level above 0.25: anything that clears it is a large shift.
        (0.40, 0.30, "drift"),
    ],
)
def test_classify(value, noise, expected):
    assert classify(value, noise) == expected


@pytest.fixture
def reference_and_frame():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.exponential(size=2000)})
    scores = rng.uniform(size=2000)
    return build_reference(train, scores), rng


def test_report_is_ok_without_drift(reference_and_frame):
    reference, rng = reference_and_frame
    live = pd.DataFrame({"a": rng.normal(size=1000), "b": rng.exponential(size=1000)})
    report = drift_report(reference, live, rng.uniform(size=1000))
    assert report["status"] == "ok"
    assert report["n_live"] == 1000 and report["n_reference"] == 2000


def test_report_flags_only_the_shifted_feature(reference_and_frame):
    reference, rng = reference_and_frame
    live = pd.DataFrame({"a": rng.normal(loc=1.0, size=1000), "b": rng.exponential(size=1000)})
    report = drift_report(reference, live, rng.uniform(size=1000))
    by_name = {row["feature"]: row["status"] for row in report["features"]}
    assert by_name == {"a": "drift", "b": "ok"}
    assert report["features"][0]["feature"] == "a"
    assert report["score"]["status"] == "ok"
    assert report["status"] == "drift"


def test_report_flags_score_drift(reference_and_frame):
    reference, rng = reference_and_frame
    live = pd.DataFrame({"a": rng.normal(size=1000), "b": rng.exponential(size=1000)})
    report = drift_report(reference, live, rng.uniform(0.5, 1.0, size=1000))
    assert report["score"]["status"] == "drift"
    assert report["status"] == "drift"


def test_reference_survives_json_round_trip(reference_and_frame):
    reference, _ = reference_and_frame
    assert DriftReference.from_dict(reference.to_dict()) == reference
