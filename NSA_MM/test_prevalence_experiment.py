import math

import numpy as np
import pandas as pd
import pytest

from baseline_experiment import labels_from_scores
from data_preparation import prepare_data
from economic_cost import evaluate_cost
from prevalence_experiment import (
    HORIZON,
    RESULT_COLUMNS,
    _trivial_benchmarks,
    class_rates,
    expected_costs,
    run_prevalence_experiment,
    run_prevalence_on_splits,
    select_prevalence_threshold,
)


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
    path = _synthetic_csv(tmp_path_factory.mktemp("prev") / "data.csv")
    return prepare_data(path, random_state=42)


# ---------------------------------------------------------- weighted cost formula
def test_weighted_cost_formula_known_values():
    # p=0.1, FPR=0.2, TPR=0.6, c_fp=1, c_fn=10, c_tp=2, c_detector=5, m=100, N=16467
    parts = expected_costs(0.2, 0.6, 0.1, 1.0, 10.0, 2.0, 5.0, 100, horizon=16467)
    assert parts["expected_fp_cost"] == pytest.approx(1.0 * 0.9 * 0.2)
    assert parts["expected_fn_cost"] == pytest.approx(10.0 * 0.1 * 0.4)
    assert parts["expected_tp_cost"] == pytest.approx(2.0 * 0.1 * 0.6)
    assert parts["expected_operating_cost"] == pytest.approx(5.0 * 100 / 16467)
    expected_total = 0.18 + 0.4 + 0.12 + 500 / 16467
    assert parts["expected_cost"] == pytest.approx(expected_total)


def test_expected_alert_rate_formula():
    parts = expected_costs(0.2, 0.6, 0.1, 1.0, 1.0, 1.0, 0.0, 0)
    assert parts["expected_alert_rate"] == pytest.approx(0.9 * 0.2 + 0.1 * 0.6)


def test_empirical_equivalence_at_empirical_prevalence():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 500)
    scores = rng.uniform(0, 1, 500)
    radius = 0.5
    pred = labels_from_scores(scores, radius)
    p = float(np.mean(y == 1))  # empirical prevalence of this split
    fpr, tpr = class_rates(scores, y, radius)
    parts = expected_costs(fpr, tpr, p, 1.0, 10.0, 3.0, 0.0, 0, horizon=500)
    empirical = evaluate_cost(y, pred, 1.0, 10.0)
    empirical_tp_cost = 3.0 * empirical["tp"]
    empirical_total = (empirical["total_cost"] + empirical_tp_cost) / 500
    assert parts["expected_cost"] == pytest.approx(empirical_total)
    assert parts["expected_alert_rate"] == pytest.approx(pred.mean())


def test_empirical_equivalence_rejects_missing_class():
    with pytest.raises(ValueError, match="both classes"):
        class_rates(np.array([0.1, 0.2]), np.array([0, 0]), 0.0)


# ------------------------------------------------------------ trivial benchmarks
def test_trivial_benchmarks_values_and_feasibility():
    normal, attack, best = _trivial_benchmarks(0.1, 1.0, 10.0, 1.0, 0.4)
    assert normal == pytest.approx(10.0 * 0.1)
    assert math.isnan(attack)           # alert rate 1 > beta
    assert best == pytest.approx(normal)

    normal, attack, best = _trivial_benchmarks(0.1, 1.0, 10.0, 1.0, 1.0)
    assert attack == pytest.approx(1.0 * 0.9 + 1.0 * 0.1)
    assert best == pytest.approx(min(normal, attack))


def test_benchmark_rows_recorded_and_savings_sign(synthetic_splits):
    full, _ = run_prevalence_on_splits(
        synthetic_splits,
        metrics=("euclidean",),
        detector_counts=(20,),
        prevalences=(0.05, 0.55),
        betas=(0.4, 1.0),
    )
    for _, row in full.iterrows():
        assert row["best_trivial_cost"] == pytest.approx(
            min(v for v in (row["always_normal_cost"], row["always_attack_cost"])
                if not math.isnan(v))
        )
        assert row["savings"] == pytest.approx(
            row["best_trivial_cost"] - row["expected_cost"]
        )
        assert row["savings_pct"] == pytest.approx(
            100 * row["savings"] / row["best_trivial_cost"]
        )
    # Savings are signed: negative values are allowed when a detector is worse.
    assert np.isfinite(full["savings"]).all()


# ----------------------------------------------------------- capacity constraint
def test_selected_radius_respects_validation_capacity():
    rng = np.random.default_rng(2)
    scores = np.round(rng.uniform(0, 3, 300), 2)
    y = rng.integers(0, 2, 300)
    for p in (0.01, 0.1, 0.55):
        for beta in (0.1, 0.4, 1.0):
            radius, _, _, _, alert = select_prevalence_threshold(
                scores, y, p, 1.0, 10.0, 1.0, beta
            )
            assert alert <= beta + 1e-12
            assert radius >= 0


def test_always_normal_is_feasible_under_zero_capacity():
    scores = np.array([0.2, 0.5, 0.9, 0.7])
    y = np.array([0, 1, 1, 0])
    radius, _, fpr, tpr, alert = select_prevalence_threshold(
        scores, y, 0.3, 1.0, 10.0, 1.0, 0.0
    )
    assert radius == pytest.approx(0.9)
    assert alert == 0.0 and fpr == 0.0 and tpr == 0.0


def test_test_capacity_violations_recorded_not_corrected(synthetic_splits):
    tampered = dict(synthetic_splits)
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) + 100.0
    full, _ = run_prevalence_on_splits(
        tampered,
        metrics=("euclidean",),
        detector_counts=(20,),
        prevalences=(0.1,),
        betas=(0.1,),
    )
    row = full.iloc[0]
    assert row["capacity_violation"] == 1
    assert row["expected_alert_rate"] > 0.9
    assert row["excess_alert_rate"] == pytest.approx(row["expected_alert_rate"] - 0.1)


# ------------------------------------------------------- validation-only selection
def test_selection_ignores_test_data(synthetic_splits):
    kwargs = dict(
        metrics=("euclidean",),
        detector_counts=(20, 40),
        prevalences=(0.05, 0.25),
        betas=(0.4, 1.0),
    )
    _, base = run_prevalence_on_splits(synthetic_splits, **kwargs)

    tampered = dict(synthetic_splits)
    tampered["y_test"] = 1 - np.asarray(synthetic_splits["y_test"])
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) * 30.0
    _, changed = run_prevalence_on_splits(tampered, **kwargs)

    cols = ["metric", "prevalence", "beta", "n_detectors", "radius",
            "validation_expected_cost"]
    pd.testing.assert_frame_equal(
        base[cols].reset_index(drop=True), changed[cols].reset_index(drop=True)
    )


# ------------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_run(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    full_path = tmp_path / "results" / "prevalence_results.csv"
    summary_path = tmp_path / "results" / "prevalence_summary.csv"

    full, summary = run_prevalence_experiment(csv, full_path, summary_path)

    saved_full = pd.read_csv(full_path)
    saved_summary = pd.read_csv(summary_path)
    assert list(saved_full.columns) == RESULT_COLUMNS
    assert len(saved_full) == 144
    assert len(saved_summary) == 36
    assert (saved_full["validation_expected_alert_rate"] <= saved_full["beta"] + 1e-12).all()
    np.testing.assert_allclose(
        saved_full["expected_operating_cost"], 5.0 * saved_full["n_detectors"] / HORIZON
    )
    for _, s in saved_summary.iterrows():
        group = saved_full[
            (saved_full["metric"] == s["metric"])
            & (saved_full["prevalence"] == s["prevalence"])
            & (saved_full["beta"] == s["beta"])
        ]
        assert s["validation_expected_cost"] == pytest.approx(
            group["validation_expected_cost"].min()
        )
