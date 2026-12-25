import numpy as np
import pandas as pd
import pytest

import constrained_experiment as ce
from baseline_experiment import labels_from_scores
from constrained_experiment import (
    RESULT_COLUMNS,
    capacity_metrics,
    run_constrained_experiment,
    run_constrained_on_splits,
    select_constrained_threshold,
)
from data_preparation import prepare_data
from economic_cost import evaluate_cost
from economic_experiment import select_cost_threshold


def _synthetic_csv(path, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array([0] * (n // 2) + [1] * (n - n // 2))
    rng.shuffle(labels)
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "f_a": rng.normal(0.0, 1.0, n) + labels * 2.5,
            "f_b": rng.normal(0.0, 1.0, n) - labels * 1.5,
            "f_c": rng.normal(5.0, 2.0, n),
            "proto": rng.choice(["tcp", "udp"], n),
            "attack_cat": np.where(labels == 1, "Exploits", "Normal"),
            "label": labels,
        }
    )
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


@pytest.fixture(scope="module")
def synthetic_splits(tmp_path_factory):
    path = _synthetic_csv(tmp_path_factory.mktemp("con") / "data.csv")
    return prepare_data(path, random_state=42)


def _bruteforce(scores, y, c_fp, c_fn, beta):
    """Reference: enumerate every candidate radius and keep feasible ones."""
    n = len(y)
    candidates = np.unique(np.concatenate([[0.0], scores]))
    best = None
    for r in candidates:
        pred = labels_from_scores(scores, r)
        alert = pred.sum() / n
        if alert > beta + 1e-12:
            continue
        cost = evaluate_cost(y, pred, c_fp, c_fn)["total_cost"]
        if best is None or cost < best[1] - 1e-12:
            best = (float(r), cost)
    return best


# ---------------------------------------------------- capacity constraint
def test_capacity_constraint_matches_bruteforce():
    rng = np.random.default_rng(0)
    scores = np.round(rng.uniform(0, 2, 150), 2)
    y = rng.integers(0, 2, 150)
    for beta in (0.1, 0.25, 0.5, 0.9):
        radius, cost, alert = select_constrained_threshold(scores, y, 1.0, 10.0, beta)
        ref_radius, ref_cost = _bruteforce(scores, y, 1.0, 10.0, beta)
        assert alert <= beta + 1e-12
        assert cost == pytest.approx(ref_cost)
        assert radius == pytest.approx(ref_radius)


def test_tight_capacity_limits_alerts_in_validation():
    scores = np.arange(10, dtype=float)
    y = np.array([0] * 5 + [1] * 5)
    # Capacity 0.3 of 10 samples => at most 3 alerts.
    radius, _, alert = select_constrained_threshold(scores, y, 1.0, 1.0, 0.3)
    pred = labels_from_scores(scores, radius)
    assert pred.sum() <= 3
    assert alert == pytest.approx(pred.sum() / 10)


# ---------------------------------------------------------------- ties
def test_tied_scores_never_split_under_constraint():
    scores = np.array([0.2, 0.7, 0.7, 0.7, 0.9, 0.1])
    y = np.array([0, 1, 0, 1, 1, 0])
    for beta in (0.3, 0.5, 1.0):
        radius, _, _ = select_constrained_threshold(scores, y, 1.0, 10.0, beta)
        pred = labels_from_scores(scores, radius)
        assert len(set(pred[1:4])) == 1


def test_tie_breaking_prefers_smallest_radius():
    # Two radii give identical cost and both are feasible: pick the smaller.
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    y = np.array([1, 0, 1, 0])
    radius, cost, _ = select_constrained_threshold(scores, y, 1.0, 1.0, 1.0)
    unconstrained, unc_cost = select_cost_threshold(scores, y, 1.0, 1.0)
    assert cost == pytest.approx(unc_cost)
    assert radius == pytest.approx(unconstrained)
    assert radius == min(
        r for r in np.unique(np.concatenate([[0.0], scores]))
        if evaluate_cost(y, labels_from_scores(scores, r), 1.0, 1.0)["total_cost"]
        == pytest.approx(cost)
    )


# ------------------------------------------------------- extreme capacities
def test_beta_zero_selects_always_normal():
    scores = np.array([0.3, 0.5, 0.9, 0.1])
    y = np.array([1, 0, 1, 0])
    radius, cost, alert = select_constrained_threshold(scores, y, 1.0, 10.0, 0.0)
    assert radius == pytest.approx(0.9)  # max score: nothing flagged
    assert alert == 0.0
    assert cost == pytest.approx(20.0)   # two missed attacks at c_fn=10
    np.testing.assert_array_equal(labels_from_scores(scores, radius), [0, 0, 0, 0])


def test_beta_one_matches_unconstrained_optimum():
    rng = np.random.default_rng(5)
    scores = rng.uniform(0, 3, 120)
    y = rng.integers(0, 2, 120)
    for c_fn in (2.0, 10.0, 50.0):
        r_c, cost_c, _ = select_constrained_threshold(scores, y, 1.0, c_fn, 1.0)
        r_u, cost_u = select_cost_threshold(scores, y, 1.0, c_fn)
        assert r_c == pytest.approx(r_u)
        assert cost_c == pytest.approx(cost_u)


def test_always_normal_feasible_with_all_scores_positive():
    scores = np.array([5.0, 6.0, 7.0])
    y = np.array([1, 1, 1])
    radius, cost, alert = select_constrained_threshold(scores, y, 1.0, 1.0, 0.0)
    assert radius == 7.0 and alert == 0.0 and cost == pytest.approx(3.0)


# ---------------------------------------------------- capacity metric helpers
def test_capacity_violation_and_excess():
    assert capacity_metrics(0.25, 0.2) == (1, pytest.approx(0.05))
    assert capacity_metrics(0.2, 0.2) == (0, 0.0)
    assert capacity_metrics(0.1, 0.4) == (0, 0.0)


# --------------------------------------------------- validation-only selection
def test_selection_ignores_test_data(synthetic_splits):
    kwargs = dict(
        metrics=("euclidean",),
        detector_counts=(20, 40),
        cost_ratios=(10.0,),
        betas=(0.2, 1.0),
    )
    _, base = run_constrained_on_splits(synthetic_splits, **kwargs)

    tampered = dict(synthetic_splits)
    tampered["y_test"] = 1 - np.asarray(synthetic_splits["y_test"])
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) * 40.0
    _, changed = run_constrained_on_splits(tampered, **kwargs)

    cols = ["metric", "c_fn", "beta", "n_detectors", "radius", "validation_cost"]
    pd.testing.assert_frame_equal(
        base[cols].reset_index(drop=True), changed[cols].reset_index(drop=True)
    )


# --------------------------------------------------- test capacity violations
def test_test_capacity_violation_is_recorded_not_corrected(synthetic_splits):
    tampered = dict(synthetic_splits)
    # Push all test scores far above every radius: test alert rate near 1.
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) + 100.0
    full, _ = run_constrained_on_splits(
        tampered,
        metrics=("euclidean",),
        detector_counts=(20,),
        cost_ratios=(10.0,),
        betas=(0.1,),
    )
    row = full.iloc[0]
    assert row["validation_alert_rate"] <= 0.1 + 1e-12
    assert row["test_alert_rate"] > 0.9
    assert row["capacity_violation"] == 1
    assert row["excess_alert_rate"] == pytest.approx(row["test_alert_rate"] - 0.1)


def test_no_violation_when_test_respects_capacity(synthetic_splits):
    full, _ = run_constrained_on_splits(
        synthetic_splits,
        metrics=("euclidean",),
        detector_counts=(20,),
        cost_ratios=(10.0,),
        betas=(1.0,),
    )
    row = full.iloc[0]
    assert row["capacity_violation"] == 0
    assert row["excess_alert_rate"] == 0.0


# ---------------------------------------------------- fit-once and comparisons
def test_each_configuration_is_fitted_once(synthetic_splits, monkeypatch):
    calls = {"fit": 0}
    real = ce.DistanceDetector

    class Counting(real):
        def fit(self, X):
            calls["fit"] += 1
            return super().fit(X)

    monkeypatch.setattr(ce, "DistanceDetector", Counting)
    run_constrained_on_splits(
        synthetic_splits,
        metrics=("euclidean", "mahalanobis"),
        detector_counts=(20, 40),
        cost_ratios=(2.0, 10.0, 50.0),
        betas=(0.1, 0.5, 1.0),
    )
    assert calls["fit"] == 4


def test_beta_one_has_zero_delta_to_unconstrained(synthetic_splits):
    full, _ = run_constrained_on_splits(
        synthetic_splits,
        metrics=("euclidean", "mahalanobis"),
        detector_counts=(20, 40),
        cost_ratios=(2.0, 10.0),
        betas=(0.5, 1.0),
    )
    at_one = full[full["beta"] == 1.0]
    # Zero delta holds for the configuration the unconstrained selection picks.
    same_m = at_one[at_one["n_detectors"] == at_one["unconstrained_m"]]
    assert len(same_m) == 4  # one per (metric, ratio)
    np.testing.assert_allclose(same_m["cost_delta"], 0.0, atol=1e-9)
    tight = full[full["beta"] == 0.5]
    assert (tight["validation_alert_rate"] <= 0.5 + 1e-12).all()


# ---------------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_run(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    full_path = tmp_path / "results" / "constrained_results.csv"
    summary_path = tmp_path / "results" / "constrained_summary.csv"

    full, summary = run_constrained_experiment(csv, full_path, summary_path)

    saved_full = pd.read_csv(full_path)
    saved_summary = pd.read_csv(summary_path)
    assert list(saved_full.columns) == RESULT_COLUMNS
    assert len(saved_full) == 144
    assert len(saved_summary) == 36
    assert set(saved_full["beta"]) == set(ce.DEFAULT_BETAS)
    assert (saved_full["validation_alert_rate"] <= saved_full["beta"] + 1e-12).all()
    np.testing.assert_allclose(
        saved_full["test_cost"], saved_full["fp"] + saved_full["c_fn"] * saved_full["fn"]
    )
    for _, s in saved_summary.iterrows():
        group = saved_full[
            (saved_full["metric"] == s["metric"])
            & (saved_full["c_fn"] == s["c_fn"])
            & (saved_full["beta"] == s["beta"])
        ]
        assert s["validation_cost"] == pytest.approx(group["validation_cost"].min())
