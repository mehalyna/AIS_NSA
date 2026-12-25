import numpy as np
import pandas as pd
import pytest

import break_even_experiment as be
from break_even_experiment import (
    RESULT_COLUMNS,
    break_even_lower_bound,
    break_even_prevalence_grid,
    find_sign_changes,
    run_break_even_experiment,
    run_break_even_on_splits,
)
from data_preparation import prepare_data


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
    path = _synthetic_csv(tmp_path_factory.mktemp("be") / "data.csv")
    return prepare_data(path, random_state=42)


# ------------------------------------------------------- theoretical bound
def test_theoretical_bound_value():
    # (c_detector * min_m / N) / (c_fn - c_tp) with the step-8 costs.
    bound = break_even_lower_bound(c_detector=5.0, min_m=50, horizon=16467,
                                   c_fn=10.0, c_tp=1.0)
    assert bound == pytest.approx((5.0 * 50 / 16467) / 9.0)


def test_bound_rejects_nonpositive_margin():
    with pytest.raises(ValueError, match="greater than c_tp"):
        break_even_lower_bound(5.0, 50, 16467, c_fn=1.0, c_tp=1.0)


def test_no_positive_savings_below_bound(synthetic_splits):
    grid = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02])
    full, _ = run_break_even_on_splits(
        synthetic_splits,
        metrics=("euclidean",),
        detector_counts=(20, 40),
        prevalences=grid,
        betas=(1.0,),
    )
    bound = full["theoretical_lower_bound"].iloc[0]
    positive = full[full["test_savings"] > 1e-12]
    assert (positive["prevalence"] > bound).all()
    # Also on validation savings.
    positive_v = full[full["validation_savings"] > 1e-12]
    assert (positive_v["prevalence"] > bound).all()


# ------------------------------------------------------------- sign changes
def test_sign_change_detection_single_crossing():
    p = [0.001, 0.002, 0.003, 0.004]
    s = [-1.0, -0.5, 0.5, 1.0]
    assert find_sign_changes(p, s) == [(0.002, 0.003)]


def test_sign_change_detection_multiple_crossings():
    p = [0.1, 0.2, 0.3, 0.4, 0.5]
    s = [1.0, -1.0, 1.0, -1.0, 1.0]
    assert find_sign_changes(p, s) == [(0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]


def test_sign_change_unsorted_input_is_sorted():
    p = [0.3, 0.1, 0.2]
    s = [1.0, -1.0, 1.0]
    assert find_sign_changes(p, s) == [(0.1, 0.2)]


def test_no_crossing_case():
    p = [0.001, 0.002, 0.003]
    assert find_sign_changes(p, [1.0, 2.0, 3.0]) == []
    assert find_sign_changes(p, [-1.0, -2.0, -3.0]) == []
    assert find_sign_changes([0.001], [1.0]) == []


def test_zero_savings_counts_as_non_positive():
    p = [0.1, 0.2, 0.3]
    assert find_sign_changes(p, [0.0, 0.0, 0.0]) == []
    assert find_sign_changes(p, [0.0, 1.0, 1.0]) == [(0.1, 0.2)]


def test_sign_change_shape_validation():
    with pytest.raises(ValueError):
        find_sign_changes([0.1, 0.2], [1.0])


# ---------------------------------------------------------------- grid
def test_prevalence_grid_bounds_and_size():
    grid = break_even_prevalence_grid()
    assert grid[0] == pytest.approx(0.0005)
    assert grid[-1] == pytest.approx(0.02)
    assert len(grid) == 196
    np.testing.assert_allclose(np.diff(grid), 0.0001, atol=1e-12)


# ------------------------------------------------------ validation-only selection
def test_selection_ignores_test_data(synthetic_splits):
    kwargs = dict(
        metrics=("euclidean",),
        detector_counts=(20, 40),
        prevalences=np.array([0.001, 0.01, 0.05, 0.25]),
        betas=(0.4,),
    )
    full, summary = run_break_even_on_splits(synthetic_splits, **kwargs)

    tampered = dict(synthetic_splits)
    tampered["y_test"] = 1 - np.asarray(synthetic_splits["y_test"])
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) * 30.0
    full_t, summary_t = run_break_even_on_splits(tampered, **kwargs)

    sel = full[full["selected"]].reset_index(drop=True)
    sel_t = full_t[full_t["selected"]].reset_index(drop=True)
    cols = ["n_detectors", "prevalence", "radius", "validation_savings"]
    pd.testing.assert_frame_equal(sel[cols], sel_t[cols])
    assert summary.loc[0, "validation_intervals"] == summary_t.loc[0, "validation_intervals"]


# ---------------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_run(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    out = tmp_path / "results" / "break_even_results.csv"
    full, summary = run_break_even_experiment(
        csv,
        out,
        metrics=("euclidean",),
        detector_counts=(20, 40),
        prevalences=np.array([0.001, 0.01, 0.05, 0.1, 0.25]),
        betas=(0.4, 1.0),
    )
    saved = pd.read_csv(out)
    assert list(saved.columns) == RESULT_COLUMNS
    assert len(saved) == 2 * 5 * 2
    assert saved["selected"].sum() == 5 * 2  # one per (prevalence, beta)
    assert len(summary) == 2
    # Savings consistency with the always-normal benchmark.
    np.testing.assert_allclose(
        saved["test_savings"], saved["test_normal_cost"] - saved["test_expected_cost"]
    )
    np.testing.assert_allclose(saved["test_normal_cost"], 10.0 * saved["prevalence"])
    assert be.DEFAULT_OUTPUT.name == "break_even_results.csv"
