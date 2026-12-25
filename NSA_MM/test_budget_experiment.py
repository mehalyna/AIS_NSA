import math

import numpy as np
import pandas as pd
import pytest

from budget_experiment import (
    RESULT_COLUMNS,
    budget_terms,
    run_budget_experiment,
    run_budget_on_splits,
    select_budget_radius,
)
from constrained_experiment import build_sweep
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
    path = _synthetic_csv(tmp_path_factory.mktemp("bud") / "data.csv")
    return prepare_data(path, random_state=42)


# ------------------------------------------------------------------ ROSI formula
def test_rosi_formula_known_values():
    # horizon=100, p=0.1, FPR=0.2, TPR=0.6, c_fp=1, c_fn=10, c_tp=1, c_detector=5, m=4
    t = budget_terms(0.2, 0.6, 0.1, 4, 1.0, 10.0, 1.0, 5.0, horizon=100)
    assert t["baseline_loss"] == pytest.approx(100.0)
    assert t["residual_loss"] == pytest.approx(40.0)
    assert t["security_cost"] == pytest.approx(44.0)
    assert t["total_cost"] == pytest.approx(84.0)
    assert t["net_benefit"] == pytest.approx(16.0)
    assert t["rosi"] == pytest.approx(100.0 * 16.0 / 44.0)


def test_rosi_is_net_over_security_identity():
    t = budget_terms(0.05, 0.9, 0.02, 50, 1.0, 10.0, 2.0, 3.0, horizon=16467)
    assert t["net_benefit"] == pytest.approx(t["baseline_loss"] - t["total_cost"])
    assert t["rosi"] == pytest.approx(100 * t["net_benefit"] / t["security_cost"])


# ------------------------------------------------------------- zero investment
def test_zero_investment_rosi_is_undefined():
    t = budget_terms(0.0, 0.0, 0.05, 0, 1.0, 10.0, 1.0, 5.0, horizon=16467)
    assert t["security_cost"] == 0.0
    assert math.isnan(t["rosi"])
    assert t["net_benefit"] == pytest.approx(0.0)
    assert t["residual_loss"] == pytest.approx(t["baseline_loss"])


# ----------------------------------------------------------- budget feasibility
def test_selected_radius_respects_validation_budget_and_capacity():
    rng = np.random.default_rng(3)
    scores = np.round(rng.uniform(0, 3, 400), 2)
    y = rng.integers(0, 2, 400)
    sweep = build_sweep(scores, y)
    n_neg, n_pos = int(np.sum(y == 0)), int(np.sum(y == 1))
    for budget in (50.0, 500.0, 5000.0):
        out = select_budget_radius(
            sweep, n_neg, n_pos, 0.05, 2, budget, 0.4, 1.0, 10.0, 1.0, 1.0,
            horizon=400,
        )
        if out is None:
            continue
        _, fpr, tpr, _ = out
        t = budget_terms(fpr, tpr, 0.05, 2, 1.0, 10.0, 1.0, 1.0, horizon=400)
        assert t["security_cost"] <= budget + 1e-9
        assert t["alert_rate"] <= 0.4 + 1e-9


def test_infeasible_when_detector_cost_exceeds_budget():
    rng = np.random.default_rng(4)
    scores = rng.uniform(0, 1, 100)
    y = rng.integers(0, 2, 100)
    sweep = build_sweep(scores, y)
    out = select_budget_radius(
        sweep, int(np.sum(y == 0)), int(np.sum(y == 1)), 0.05, 500, 1000.0, 1.0,
        1.0, 10.0, 1.0, 5.0, horizon=16467,
    )
    assert out is None  # fixed cost 5*500 = 2500 > 1000


# -------------------------------------------------------- no-deployment selection
def test_no_deployment_when_budget_is_zero(synthetic_splits):
    full, summary = run_budget_on_splits(
        synthetic_splits,
        metrics=("euclidean",),
        detector_counts=(20, 40),
        prevalences=(0.05, 0.1),
        budgets=(0.0,),
    )
    assert (summary["decision"] == "always_normal").all()
    assert (full.loc[full["decision"] == "detector", "feasible"] == 0).all()


def test_always_normal_wins_when_detectors_are_too_expensive(synthetic_splits):
    _, summary = run_budget_on_splits(
        synthetic_splits,
        metrics=("euclidean",),
        detector_counts=(20,),
        c_detector=1e6,
        prevalences=(0.05,),
        budgets=(1e9,),
    )
    assert summary.iloc[0]["decision"] == "always_normal"


# ------------------------------------------------------- validation-only selection
def test_selection_ignores_test_data(synthetic_splits):
    kwargs = dict(
        metrics=("euclidean",),
        detector_counts=(20, 40),
        prevalences=(0.05, 0.1),
        budgets=(1000.0, 4000.0),
    )
    _, base = run_budget_on_splits(synthetic_splits, **kwargs)

    tampered = dict(synthetic_splits)
    tampered["y_test"] = 1 - np.asarray(synthetic_splits["y_test"])
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) * 30.0
    _, changed = run_budget_on_splits(tampered, **kwargs)

    cols = ["metric", "prevalence", "budget", "decision", "n_detectors", "radius",
            "validation_total_cost"]
    pd.testing.assert_frame_equal(
        base[cols].reset_index(drop=True), changed[cols].reset_index(drop=True)
    )


# ---------------------------------------------------------- test budget violation
def test_test_budget_violation_recorded_not_corrected(synthetic_splits):
    tampered = dict(synthetic_splits)
    # Push every test score above all radii: test security cost explodes.
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) + 100.0
    full, summary = run_budget_on_splits(
        tampered,
        metrics=("euclidean",),
        detector_counts=(20,),
        c_detector=0.0,
        prevalences=(0.1,),
        budgets=(1000.0,),
    )
    chosen = full[full["selected"] == 1]
    detector_rows = chosen[chosen["decision"] == "detector"]
    assert len(detector_rows) == 1
    row = detector_rows.iloc[0]
    assert row["validation_security_cost"] <= 1000.0 + 1e-6
    assert row["security_cost"] > 1000.0
    assert row["budget_violation"] == 1
    assert row["excess_security_cost"] == pytest.approx(row["security_cost"] - 1000.0)


# ----------------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_run(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    full_path = tmp_path / "results" / "budget_results.csv"
    summary_path = tmp_path / "results" / "budget_summary.csv"
    full, summary = run_budget_experiment(csv, full_path, summary_path)

    saved_full = pd.read_csv(full_path)
    saved_summary = pd.read_csv(summary_path)
    assert list(saved_full.columns) == RESULT_COLUMNS
    # 2 metrics x 4 m x 3 p x 5 budgets detector rows, plus 2 x 3 x 5 always-normal rows.
    assert len(saved_full) == 2 * 4 * 3 * 5 + 2 * 3 * 5
    assert len(saved_summary) == 2 * 3 * 5
    assert (saved_summary["decision"].isin(["detector", "always_normal"])).all()
    feasible = saved_full[saved_full["feasible"] == 1]
    assert (feasible["validation_security_cost"] <= feasible["budget"] + 1e-6).all()
    np.testing.assert_allclose(
        saved_full.loc[saved_full["decision"] == "always_normal", "net_benefit"], 0.0,
        atol=1e-6,
    )
