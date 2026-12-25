import numpy as np
import pandas as pd
import pytest

import sensitivity_experiment as se
from economic_cost import evaluate_cost
from sensitivity_experiment import (
    RESULT_COLUMNS,
    cost_ratios_from_string,
    rate_metrics,
    run_sensitivity_experiment,
    run_sensitivity_on_splits,
    select_best_configurations,
    trivial_strategy_costs,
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
    from data_preparation import prepare_data

    path = _synthetic_csv(tmp_path_factory.mktemp("sens") / "data.csv")
    return prepare_data(path, random_state=42)


# ------------------------------------------------------------ cost ratios
def test_ratio_column_and_costs_follow_c_fn_over_c_fp(synthetic_splits):
    full, _ = run_sensitivity_on_splits(
        synthetic_splits,
        metrics=("euclidean",),
        detector_counts=(20,),
        c_fp=2.0,
        cost_ratios=(3.0,),
    )
    row = full.iloc[0]
    assert row["c_fp"] == 2.0
    assert row["c_fn"] == pytest.approx(6.0)
    assert row["cost_ratio"] == pytest.approx(3.0)
    assert row["test_cost"] == pytest.approx(2.0 * row["fp"] + 6.0 * row["fn"])


def test_ratio_parsing_and_validation():
    assert cost_ratios_from_string("0.5,1, 10") == (0.5, 1.0, 10.0)
    with pytest.raises(ValueError):
        cost_ratios_from_string("")
    with pytest.raises(ValueError, match="non-negative"):
        cost_ratios_from_string("1,-2")
    with pytest.raises(ValueError, match="finite and positive"):
        run_sensitivity_on_splits({}, c_fp=0.0, cost_ratios=(1.0,))


# ------------------------------------------------------- FPR and alert rate
def test_fpr_and_alert_rate_known_values():
    fpr, alert = rate_metrics(tn=3, fp=1, fn=2, tp=4)
    assert fpr == pytest.approx(0.25)       # 1 / (3 + 1)
    assert alert == pytest.approx(5 / 10)   # (4 + 1) / 10


def test_fpr_and_alert_rate_zero_denominators():
    assert rate_metrics(tn=0, fp=0, fn=3, tp=0) == (0.0, 0.0)
    fpr, alert = rate_metrics(tn=0, fp=0, fn=0, tp=0)
    assert fpr == 0.0 and alert == 0.0
    fpr, alert = rate_metrics(tn=5, fp=0, fn=0, tp=0)
    assert fpr == 0.0 and alert == 0.0


# ------------------------------------------------------- trivial strategies
def test_trivial_strategy_costs_known_values():
    y = np.array([0, 0, 1, 1, 1])  # 2 normal, 3 attack
    always_normal, always_attack = trivial_strategy_costs(y, c_fp=2.0, c_fn=5.0)
    assert always_normal == pytest.approx(15.0)  # 5 * 3 missed attacks
    assert always_attack == pytest.approx(4.0)   # 2 * 2 flagged normals
    # Cross-check against evaluate_cost on constant predictions.
    assert evaluate_cost(y, np.zeros(5, int), 2.0, 5.0)["total_cost"] == pytest.approx(15.0)
    assert evaluate_cost(y, np.ones(5, int), 2.0, 5.0)["total_cost"] == pytest.approx(4.0)


def test_trivial_costs_recorded_in_rows(synthetic_splits):
    full, _ = run_sensitivity_on_splits(
        synthetic_splits,
        metrics=("mahalanobis",),
        detector_counts=(20,),
        cost_ratios=(1.0, 10.0),
    )
    y_test = np.asarray(synthetic_splits["y_test"])
    n_att = int(np.sum(y_test == 1))
    n_norm = int(np.sum(y_test == 0))
    for _, row in full.iterrows():
        assert row["always_normal_cost"] == pytest.approx(row["c_fn"] * n_att)
        assert row["always_attack_cost"] == pytest.approx(row["c_fp"] * n_norm)
        assert row["best_trivial_cost"] == pytest.approx(
            min(row["always_normal_cost"], row["always_attack_cost"])
        )


# ------------------------------------------------- validation-only selection
def test_selection_ignores_test_data(synthetic_splits):
    kwargs = dict(
        metrics=("euclidean", "mahalanobis"),
        detector_counts=(20, 40),
        cost_ratios=(1.0, 10.0),
    )
    _, base = run_sensitivity_on_splits(synthetic_splits, **kwargs)

    tampered = dict(synthetic_splits)
    tampered["y_test"] = 1 - np.asarray(synthetic_splits["y_test"])
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) * 30.0
    _, changed = run_sensitivity_on_splits(tampered, **kwargs)

    key = ["c_fn", "metric"]
    pd.testing.assert_frame_equal(
        base[key + ["n_detectors", "radius", "validation_cost"]].reset_index(drop=True),
        changed[key + ["n_detectors", "radius", "validation_cost"]].reset_index(drop=True),
    )


def test_selection_picks_minimum_validation_cost():
    df = pd.DataFrame(
        [
            {"c_fn": 10.0, "metric": "euclidean", "n_detectors": 50,
             "validation_cost": 90.0, "test_cost": 1.0},
            {"c_fn": 10.0, "metric": "euclidean", "n_detectors": 100,
             "validation_cost": 70.0, "test_cost": 999.0},
            {"c_fn": 10.0, "metric": "euclidean", "n_detectors": 200,
             "validation_cost": 80.0, "test_cost": 0.0},
        ]
    )
    best = select_best_configurations(df)
    assert len(best) == 1
    assert best.iloc[0]["n_detectors"] == 100  # chosen by validation, not test


def test_selection_tie_break_is_deterministic():
    df = pd.DataFrame(
        [
            {"c_fn": 1.0, "metric": "mahalanobis", "n_detectors": 200,
             "validation_cost": 50.0},
            {"c_fn": 1.0, "metric": "mahalanobis", "n_detectors": 50,
             "validation_cost": 50.0},
            {"c_fn": 1.0, "metric": "mahalanobis", "n_detectors": 100,
             "validation_cost": 50.0},
        ]
    )
    best_a = select_best_configurations(df)
    best_b = select_best_configurations(df.iloc[::-1].reset_index(drop=True))
    assert best_a.iloc[0]["n_detectors"] == 50
    pd.testing.assert_frame_equal(best_a, best_b)


def test_each_configuration_is_fitted_once(synthetic_splits, monkeypatch):
    calls = {"fit": 0}
    real = se.DistanceDetector

    class Counting(real):
        def fit(self, X):
            calls["fit"] += 1
            return super().fit(X)

    monkeypatch.setattr(se, "DistanceDetector", Counting)
    run_sensitivity_on_splits(
        synthetic_splits,
        metrics=("euclidean", "mahalanobis"),
        detector_counts=(20, 40),
        cost_ratios=(0.5, 1.0, 2.0, 5.0),
    )
    assert calls["fit"] == 4  # 2 metrics x 2 counts, independent of ratio count


# --------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_run(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    full_path = tmp_path / "results" / "sensitivity_results.csv"
    summary_path = tmp_path / "results" / "sensitivity_summary.csv"

    full, summary = run_sensitivity_experiment(
        csv, full_path, summary_path
    )

    saved_full = pd.read_csv(full_path)
    saved_summary = pd.read_csv(summary_path)
    assert list(saved_full.columns) == RESULT_COLUMNS
    assert len(saved_full) == 64
    assert len(saved_summary) == 16
    assert set(saved_full["cost_ratio"]) == set(se.DEFAULT_RATIOS)

    assert full["fpr"].between(0, 1).all()
    assert full["alert_rate"].between(0, 1).all()
    # Each summary row is the validation-cost minimum within its group.
    for _, s in saved_summary.iterrows():
        group = saved_full[
            (saved_full["c_fn"] == s["c_fn"]) & (saved_full["metric"] == s["metric"])
        ]
        assert s["validation_cost"] == pytest.approx(group["validation_cost"].min())
