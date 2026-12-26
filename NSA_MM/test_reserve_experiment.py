import math

import numpy as np
import pandas as pd
import pytest

import reserve_experiment as rs
from budget_experiment import run_budget_on_splits
from constrained_experiment import run_constrained_on_splits
from data_preparation import prepare_data
from reserve_experiment import (
    RESULT_COLUMNS,
    aggregate_reserve,
    run_reserve_experiment,
    run_reserve_on_splits,
    violation_flags,
)

SMALL = dict(metrics=("euclidean",), detector_counts=(20, 40),
             a_betas=(0.1, 0.4), a_deltas=(0.0, 0.01),
             b_budgets=(1000.0,), b_rhos=(0.0, 0.2))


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
def csv_path(tmp_path_factory):
    return _synthetic_csv(tmp_path_factory.mktemp("res") / "data.csv")


@pytest.fixture(scope="module")
def splits42(csv_path):
    return prepare_data(csv_path, random_state=42)


# ---------------------------------------------------------- reserve constraints
def test_scenario_a_optimizes_under_reserved_limit(splits42):
    rows = run_reserve_on_splits(splits42, 42, **SMALL)
    a = rows[rows["scenario"] == "A"]
    assert (np.isclose(a["effective_limit"], a["original_limit"] - a["reserve"])).all()


def test_scenario_b_detectors_respect_reserved_budget(splits42, monkeypatch):
    captured = []
    real = rs.select_budget_radius

    def spy(*args, **kwargs):
        captured.append(args[5])  # budget argument
        return real(*args, **kwargs)

    monkeypatch.setattr(rs, "select_budget_radius", spy)
    rows = run_reserve_on_splits(splits42, 42, **SMALL)
    b = rows[rows["scenario"] == "B"]
    assert set(np.round(captured, 6)) == {1000.0, 800.0}
    assert (np.isclose(b["effective_limit"], 1000.0 * (1 - b["reserve"]))).all()


# --------------------------------------------------------- original-limit evaluation
def test_violation_is_judged_against_original_limit():
    # With original limit 0.1, an alert of 0.095 (above a reserved 0.09) is not a violation.
    viol, excess = violation_flags(0.095, 0.1)
    assert viol == 0 and excess == 0.0
    viol, excess = violation_flags(0.105, 0.1)
    assert viol == 1 and excess == pytest.approx(0.005)


def test_reported_violation_uses_original_beta(splits42):
    rows = run_reserve_on_splits(splits42, 42, **SMALL)
    a = rows[rows["scenario"] == "A"]
    expected = (a["alert_rate"] > a["original_limit"] + 1e-9).astype(int)
    assert (a["violation"].to_numpy() == expected.to_numpy()).all()


# ------------------------------------------------------------- zero-reserve equivalence
def test_zero_reserve_matches_constrained_experiment(splits42):
    rows = run_reserve_on_splits(splits42, 42, **SMALL)
    zero = rows[(rows["scenario"] == "A") & (rows["reserve"] == 0.0)]
    ref_full, ref_summary = run_constrained_on_splits(
        splits42,
        metrics=("euclidean",),
        detector_counts=(20, 40),
        cost_ratios=(10.0,),
        betas=(0.1, 0.4),
    )
    for _, r in zero.iterrows():
        ref = ref_summary[(ref_summary["beta"] == r["original_limit"])].iloc[0]
        assert r["selected_m"] == ref["n_detectors"]
        assert r["radius"] == pytest.approx(ref["radius"])
        assert r["test_cost"] == pytest.approx(ref["test_cost"])


def test_zero_reserve_matches_budget_experiment(splits42):
    rows = run_reserve_on_splits(splits42, 42, **SMALL)
    zero = rows[(rows["scenario"] == "B") & (rows["reserve"] == 0.0)]
    _, ref_summary = run_budget_on_splits(
        splits42,
        metrics=("euclidean",),
        detector_counts=(20, 40),
        prevalences=(0.05,),
        budgets=(1000.0,),
        beta=0.1,
    )
    ref = ref_summary.iloc[0]
    row = zero.iloc[0]
    assert row["selected_m"] == ref["n_detectors"]
    assert row["test_cost"] == pytest.approx(ref["total_cost"])


# ------------------------------------------------------------- paired differences
def test_additional_cost_is_paired_difference_and_aggregates(splits42):
    rows = run_reserve_on_splits(splits42, 42, **SMALL)
    zero = rows[rows["reserve"] == 0.0].set_index(
        ["scenario", "metric", "original_limit"])["test_cost"]
    for _, r in rows.iterrows():
        base = zero.loc[(r["scenario"], r["metric"], r["original_limit"])]
        assert r["additional_cost_vs_zero"] == pytest.approx(r["test_cost"] - base)
    assert (rows.loc[rows["reserve"] == 0.0, "additional_cost_vs_zero"].abs() < 1e-9).all()

    summary = aggregate_reserve(rows)
    group = rows[(rows["scenario"] == "A") & (rows["original_limit"] == 0.1)
                 & (rows["reserve"] == 0.01)]
    srow = summary[(summary["scenario"] == "A") & (summary["original_limit"] == 0.1)
                   & (summary["reserve"] == 0.01)].iloc[0]
    assert srow["mean_additional_cost"] == pytest.approx(
        group["additional_cost_vs_zero"].mean())


def test_aggregate_known_values():
    results = pd.DataFrame(
        {
            "scenario": ["A"] * 4,
            "metric": ["euclidean"] * 4,
            "original_limit": [0.1] * 4,
            "reserve": [0.01] * 4,
            "violation": [0, 1, 1, 0],
            "excess": [0.0, 0.002, 0.004, 0.0],
            "test_cost": [10.0, 12.0, 14.0, 16.0],
            "additional_cost_vs_zero": [1.0, 2.0, 3.0, 4.0],
            "deployed": [np.nan] * 4,
            "net_benefit": [np.nan] * 4,
            "capacity_violation": [np.nan] * 4,
            "selected_m": [50, 50, 100, 100],
        }
    )
    row = aggregate_reserve(results).iloc[0]
    assert row["violation_frequency"] == pytest.approx(0.5)
    assert row["max_excess"] == pytest.approx(0.004)
    assert row["mean_additional_cost"] == pytest.approx(2.5)
    assert row["sd_additional_cost"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert row["mean_test_cost"] == pytest.approx(13.0)
    assert math.isnan(row["deployment_frequency"])


# ----------------------------------------------------------- no-deployment feasibility
def test_no_deployment_when_reserve_leaves_no_feasible_detector(splits42):
    # Budget 250 with c_detector=5 and m>=50 leaves no room for any detector.
    rows = run_reserve_on_splits(
        splits42, 42, metrics=("euclidean",), detector_counts=(50,),
        a_betas=(0.1,), a_deltas=(0.0,), b_budgets=(250.0,), b_rhos=(0.0, 0.2),
    )
    b = rows[rows["scenario"] == "B"]
    assert (b["decision"] == "always_normal").all()
    assert (b["deployed"] == 0).all()
    assert (b["security_cost"] == 0.0).all()


# -------------------------------------------------------- validation-only selection
def test_selection_ignores_test_data(splits42):
    base = run_reserve_on_splits(splits42, 42, **SMALL)
    tampered = dict(splits42)
    tampered["y_test"] = 1 - np.asarray(splits42["y_test"])
    tampered["X_test"] = np.asarray(splits42["X_test"]) * 30.0
    changed = run_reserve_on_splits(tampered, 42, **SMALL)
    cols = ["scenario", "metric", "original_limit", "reserve", "selected_m", "radius",
            "validation_cost", "decision"]
    pd.testing.assert_frame_equal(
        base[cols].reset_index(drop=True), changed[cols].reset_index(drop=True)
    )


# ------------------------------------------------------------- shared fits
def test_each_detector_fitted_once_per_seed(splits42, monkeypatch):
    calls = {"fit": 0}
    real = rs.DistanceDetector

    class Counting(real):
        def fit(self, X):
            calls["fit"] += 1
            return super().fit(X)

    monkeypatch.setattr(rs, "DistanceDetector", Counting)
    run_reserve_on_splits(splits42, 42, metrics=("euclidean", "mahalanobis"),
                          detector_counts=(20, 40), a_betas=(0.1, 0.2, 0.4),
                          a_deltas=(0.0, 0.01, 0.02), b_budgets=(500.0, 1000.0),
                          b_rhos=(0.0, 0.1))
    assert calls["fit"] == 4


# ------------------------------------------------------------------ end-to-end
def test_end_to_end_synthetic_run(csv_path, tmp_path):
    out_r = tmp_path / "results" / "reserve_results.csv"
    out_s = tmp_path / "results" / "reserve_summary.csv"
    results, summary = run_reserve_experiment(
        csv_path, out_r, out_s, seeds=(1, 2),
        metrics=("euclidean",), detector_counts=(20, 40),
    )
    saved = pd.read_csv(out_r)
    saved_summary = pd.read_csv(out_s)
    assert list(saved.columns) == RESULT_COLUMNS
    assert len(saved) == 2 * (3 * 5 + 2 * 5)     # per seed: A 15 + B 10 (metric=1)
    assert len(saved_summary) == 3 * 5 + 2 * 5
