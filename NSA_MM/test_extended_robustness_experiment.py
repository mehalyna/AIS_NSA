import math

import numpy as np
import pandas as pd
import pytest

import extended_robustness_experiment as er
from budget_experiment import budget_terms
from data_preparation import prepare_data
from extended_robustness_experiment import (
    RESULT_COLUMNS,
    aggregate_extended,
    crossing_summary,
    run_extended_robustness_experiment,
    run_seed_on_splits,
    _prev_select,
)
from prevalence_experiment import select_prevalence_threshold

GRID_SMALL = np.array([0.001, 0.005, 0.01, 0.02])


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
    return _synthetic_csv(tmp_path_factory.mktemp("erob") / "data.csv")


@pytest.fixture(scope="module")
def splits42(csv_path):
    return prepare_data(csv_path, random_state=42)


SMALL = dict(metrics=("euclidean",), detector_counts=(20, 40), grid=GRID_SMALL)


# ------------------------------------------------------------- shared score reuse
def test_each_detector_fitted_and_scored_once_per_seed(splits42, monkeypatch):
    calls = {"fit": 0, "score": 0}
    real = er.DistanceDetector

    class Counting(real):
        def fit(self, X):
            calls["fit"] += 1
            return super().fit(X)

        def score_samples(self, X):
            calls["score"] += 1
            return super().score_samples(X)

    monkeypatch.setattr(er, "DistanceDetector", Counting)
    run_seed_on_splits(splits42, 42, metrics=("euclidean", "mahalanobis"),
                       detector_counts=(20, 40), grid=GRID_SMALL)
    assert calls["fit"] == 4                 # 2 metrics x 2 counts, all scenarios
    assert calls["score"] == 8               # validation + test once per config


# --------------------------------------------------------- validation-only selection
def test_scenario_b_and_d_selection_ignores_test_data(splits42):
    base = run_seed_on_splits(splits42, 42, **SMALL)

    tampered = dict(splits42)
    tampered["y_test"] = 1 - np.asarray(splits42["y_test"])
    tampered["X_test"] = np.asarray(splits42["X_test"]) * 30.0
    changed = run_seed_on_splits(tampered, 42, **SMALL)

    for scenario, cols in (
        ("B", ["metric", "prevalence", "selected_m", "radius", "validation_total_cost"]),
        ("D", ["metric", "budget", "decision", "selected_m", "radius",
               "validation_total_cost"]),
    ):
        a = base[base["scenario"] == scenario][cols].reset_index(drop=True)
        b = changed[changed["scenario"] == scenario][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)


def test_prevalence_selection_matches_existing_module():
    rng = np.random.default_rng(7)
    scores = np.round(rng.uniform(0, 3, 300), 2)
    y = rng.integers(0, 2, 300)
    from distance_detector import DistanceDetector  # noqa: F401  (import check)
    from constrained_experiment import build_sweep

    sweep = build_sweep(scores, y)
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    for p in (0.001, 0.05, 0.25):
        for beta in (0.1, 1.0):
            r_new, c_new = _prev_select(sweep, n_pos, n_neg, p, 1.0, 10.0, 1.0, beta)
            r_ref, c_ref, *_ = select_prevalence_threshold(scores, y, p, 1.0, 10.0, 1.0, beta)
            assert r_new == pytest.approx(r_ref)
            assert c_new == pytest.approx(c_ref)


# ------------------------------------------------------------------ aggregation
def test_aggregation_known_values_and_nan_exclusion():
    results = pd.DataFrame(
        {
            "scenario": ["D"] * 4,
            "metric": ["euclidean"] * 4,
            "budget": [250.0] * 4,
            "net_benefit": [1.0, 2.0, 3.0, np.nan],
            "rosi": [np.nan, np.nan, np.nan, np.nan],
            "deployed": [1, 0, 1, 1],
            "budget_violation": [0, 0, 1, 0],
            "capacity_violation": [0, 0, 0, 0],
            "selected_m": [50, 50, 100, 50],
        }
    )
    summary = aggregate_extended(results)
    nb = summary[(summary.variable == "net_benefit")].iloc[0]
    assert nb["n"] == 3
    assert nb["mean"] == pytest.approx(2.0)
    assert nb["median"] == pytest.approx(2.0)
    assert nb["min"] == pytest.approx(1.0)
    assert nb["max"] == pytest.approx(3.0)
    assert nb["sd"] == pytest.approx(np.std([1, 2, 3], ddof=1))
    dep = summary[summary.variable == "deployed"].iloc[0]
    assert dep["mean"] == pytest.approx(0.75)   # frequency


def test_undefined_rosi_is_excluded_from_mean():
    t = budget_terms(0.0, 0.0, 0.05, 0, 1.0, 10.0, 1.0, 5.0, horizon=16467)
    assert math.isnan(t["rosi"])
    results = pd.DataFrame(
        {"scenario": ["D"] * 2, "metric": ["euclidean"] * 2, "budget": [250.0] * 2,
         "rosi": [t["rosi"], 50.0]}
    )
    row = aggregate_extended(results)
    rosi = row[row.variable == "rosi"].iloc[0]
    assert rosi["n"] == 1
    assert rosi["mean"] == pytest.approx(50.0)


# ---------------------------------------------------------- missing crossings
def test_no_crossing_gives_nan_midpoints_and_zero_frequency():
    grid = np.array([0.001, 0.002, 0.003])
    out = crossing_summary(grid, np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.5, 0.5]))
    assert math.isnan(out["midpoint_validation"])
    assert math.isnan(out["midpoint_test"])
    assert out["has_validation_crossing"] == 0
    assert out["has_test_crossing"] == 0
    assert out["validation_intervals"] == "none"


def test_multiple_crossings_are_all_counted_midpoint_uses_first():
    grid = np.array([0.1, 0.2, 0.3, 0.4])
    out = crossing_summary(grid, np.array([1.0, -1.0, 1.0, -1.0]),
                           np.array([-1.0, -1.0, -1.0, -1.0]))
    assert out["n_validation_crossings"] == 3
    assert out["midpoint_validation"] == pytest.approx((0.1 + 0.2) / 2)
    assert out["n_test_crossings"] == 0
    assert math.isnan(out["midpoint_test"])


def test_single_crossing_midpoint():
    grid = np.array([0.001, 0.002, 0.003])
    out = crossing_summary(grid, np.array([-1.0, 1.0, 1.0]), np.array([-1.0, -1.0, 1.0]))
    assert out["midpoint_validation"] == pytest.approx(0.0015)
    assert out["midpoint_test"] == pytest.approx(0.0025)


# ------------------------------------------------------------------ end-to-end
def test_end_to_end_synthetic_run(csv_path, tmp_path):
    out_r = tmp_path / "results" / "extended_robustness_results.csv"
    out_s = tmp_path / "results" / "extended_robustness_summary.csv"
    results, summary = run_extended_robustness_experiment(
        csv_path, out_r, out_s, seeds=(1, 2), metrics=("euclidean",),
        detector_counts=(20, 40), grid=GRID_SMALL,
    )
    saved = pd.read_csv(out_r)
    saved_summary = pd.read_csv(out_s)
    assert list(saved.columns) == RESULT_COLUMNS
    counts = saved["scenario"].value_counts().to_dict()
    assert counts["A"] == 1 * 3 * 2
    assert counts["B"] == 1 * 6 * 2
    assert counts["B_max"] == 1 * 2
    assert counts["C"] == 1 * 2
    assert counts["C_curve"] == 1 * len(GRID_SMALL) * 2
    assert counts["D"] == 1 * 5 * 2
    assert len(saved_summary) > 0
    d = saved[saved["scenario"] == "D"]
    assert (d.loc[d["decision"] == "always_normal", "rosi"].isna()).all()
