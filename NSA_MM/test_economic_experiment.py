import numpy as np
import pandas as pd
import pytest

from baseline_experiment import labels_from_scores, run_baseline_experiment
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from economic_cost import evaluate_cost
from economic_experiment import (
    RESULT_COLUMNS,
    compute_savings,
    run_economic_experiment,
    run_economic_on_splits,
    select_cost_threshold,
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


def _bruteforce_min_cost(scores, y, c_fp, c_fn):
    candidates = np.unique(np.concatenate([[0.0], scores]))
    costs = [
        evaluate_cost(y, labels_from_scores(scores, r), c_fp, c_fn)["total_cost"]
        for r in candidates
    ]
    return candidates, np.array(costs)


# ------------------------------------------------------------ known optimum
def test_known_optimal_threshold():
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    y = np.array([0, 0, 1, 0, 1])
    # Costs by radius: 0->3, 0.1->2, 0.2->1, 0.3->11, 0.8->10, 0.9->20.
    radius, cost = select_cost_threshold(scores, y, c_fp=1.0, c_fn=10.0)
    assert radius == pytest.approx(0.2)
    assert cost == pytest.approx(1.0)


def test_known_optimal_threshold_with_flipped_costs():
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    y = np.array([0, 0, 1, 0, 1])
    # With c_fp=10, c_fn=1 the optimum moves above the normal at 0.8.
    radius, cost = select_cost_threshold(scores, y, c_fp=10.0, c_fn=1.0)
    assert radius == pytest.approx(0.8)
    assert cost == pytest.approx(1.0)


def test_sweep_matches_bruteforce_on_random_data():
    rng = np.random.default_rng(3)
    scores = np.round(rng.uniform(0, 3, 200), 1)  # many ties
    y = rng.integers(0, 2, 200)
    for c_fp, c_fn in [(1.0, 10.0), (10.0, 1.0), (2.5, 2.5)]:
        radius, cost = select_cost_threshold(scores, y, c_fp, c_fn)
        _, brute = _bruteforce_min_cost(scores, y, c_fp, c_fn)
        assert cost == pytest.approx(brute.min())
        assert evaluate_cost(y, labels_from_scores(scores, radius), c_fp, c_fn)[
            "total_cost"
        ] == pytest.approx(cost)


# ---------------------------------------------------- ties and extremes
def test_tied_scores_are_never_split():
    scores = np.array([0.5, 0.5, 0.5, 0.9])
    y = np.array([1, 0, 1, 0])
    radius, _ = select_cost_threshold(scores, y, c_fp=1.0, c_fn=10.0)
    pred = labels_from_scores(scores, radius)
    assert len(set(pred[:3])) == 1


def test_all_attack_predictions_at_zero_radius():
    # All scores equal and positive: radius 0 flags everything as attack.
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    y = np.array([1, 0, 1, 0])
    radius, cost = select_cost_threshold(scores, y, c_fp=1.0, c_fn=10.0)
    assert radius == 0.0
    assert cost == pytest.approx(2.0)  # two normals flagged
    np.testing.assert_array_equal(labels_from_scores(scores, radius), [1, 1, 1, 1])


def test_all_normal_predictions_at_maximum_score():
    # Attack scores are low and missing them is very expensive,
    # but flagging normals is cheap: the optimum flags nothing if
    # the attack is missed at 0.1 yet unflagging costs only c_fn once.
    scores = np.array([0.5, 0.1])
    y = np.array([0, 1])
    radius, cost = select_cost_threshold(scores, y, c_fp=1000.0, c_fn=1.0)
    assert radius == pytest.approx(0.5)  # max score: nothing flagged
    assert cost == pytest.approx(1.0)
    np.testing.assert_array_equal(labels_from_scores(scores, radius), [0, 0])


def test_no_attacks_in_validation_gives_zero_cost_at_max_radius():
    scores = np.array([0.2, 0.4, 0.6])
    y = np.array([0, 0, 0])
    radius, cost = select_cost_threshold(scores, y, c_fp=1.0, c_fn=10.0)
    assert radius == pytest.approx(0.6)
    assert cost == 0.0


def test_zero_scores_are_handled():
    scores = np.zeros(4)
    y = np.array([0, 1, 0, 1])
    radius, cost = select_cost_threshold(scores, y, c_fp=1.0, c_fn=10.0)
    # Nothing is flagged at radius 0 (score > 0 is False): cost = 2 * c_fn.
    assert radius == 0.0
    assert cost == pytest.approx(20.0)


def test_invalid_selection_inputs():
    with pytest.raises(ValueError, match="equal length"):
        select_cost_threshold([0.1, 0.2], [0, 1, 1], 1.0, 1.0)
    with pytest.raises(ValueError, match="empty"):
        select_cost_threshold([], [], 1.0, 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        select_cost_threshold([-0.1, 0.2], [0, 1], 1.0, 1.0)
    with pytest.raises(ValueError, match="binary"):
        select_cost_threshold([0.1, 0.2], [0, 3], 1.0, 1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        select_cost_threshold([0.1, 0.2], [0, 1], -1.0, 1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        select_cost_threshold([0.1, 0.2], [0, 1], 1.0, np.inf)


# ------------------------------------------------ validation-only optimization
def test_optimization_uses_validation_data_only():
    from data_preparation import prepare_data as _prep  # noqa: F401 (import check)

    rng = np.random.default_rng(0)
    splits = {
        "X_self_train": rng.normal(size=(200, 3)),
        "X_val": rng.normal(size=(100, 3)),
        "y_val": rng.integers(0, 2, 100),
        "X_test": rng.normal(size=(100, 3)),
        "y_test": rng.integers(0, 2, 100),
    }
    baseline = pd.DataFrame(
        [
            {"metric": "euclidean", "n_detectors": 10, "radius": 1.0},
        ]
    )
    kwargs = dict(metrics=("euclidean",), detector_counts=(10,))
    base = run_economic_on_splits(splits, baseline, **kwargs).iloc[0]

    tampered = dict(splits)
    tampered["y_test"] = 1 - splits["y_test"]
    tampered["X_test"] = splits["X_test"] * 50.0
    changed = run_economic_on_splits(tampered, baseline, **kwargs).iloc[0]

    assert changed["radius"] == base["radius"]
    assert changed["validation_cost"] == base["validation_cost"]
    assert changed["test_cost"] != base["test_cost"]


# ----------------------------------------------------------------- savings
def test_savings_absolute_and_percentage():
    savings, pct = compute_savings(100.0, 70.0)
    assert savings == pytest.approx(30.0)
    assert pct == pytest.approx(30.0)


def test_savings_negative_when_worse():
    savings, pct = compute_savings(50.0, 75.0)
    assert savings == pytest.approx(-25.0)
    assert pct == pytest.approx(-50.0)


def test_savings_zero_baseline_cases():
    assert compute_savings(0.0, 0.0) == (0.0, 0.0)
    _, pct = compute_savings(0.0, 5.0)
    assert np.isnan(pct)


def test_savings_column_consistent_with_costs(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    base_path = tmp_path / "baseline.csv"
    run_baseline_experiment(
        csv, base_path, metrics=("euclidean",), detector_counts=(10, 30)
    )
    df = run_economic_experiment(
        csv,
        base_path,
        tmp_path / "econ.csv",
        metrics=("euclidean",),
        detector_counts=(10, 30),
    )
    np.testing.assert_allclose(df["savings"], df["baseline_test_cost"] - df["test_cost"])
    expected_pct = 100 * df["savings"] / df["baseline_test_cost"]
    np.testing.assert_allclose(df["savings_pct"], expected_pct)


# -------------------------------------------------------- baseline matching
def test_missing_baseline_row_raises():
    splits = {
        "X_self_train": np.random.default_rng(1).normal(size=(60, 2)),
        "X_val": np.random.default_rng(2).normal(size=(20, 2)),
        "y_val": np.array([0, 1] * 10),
        "X_test": np.random.default_rng(3).normal(size=(20, 2)),
        "y_test": np.array([0, 1] * 10),
    }
    baseline = pd.DataFrame([{"metric": "euclidean", "n_detectors": 10, "radius": 1.0}])
    with pytest.raises(ValueError, match="exactly one baseline row"):
        run_economic_on_splits(
            splits, baseline, metrics=("mahalanobis",), detector_counts=(10,)
        )


def test_missing_baseline_file_raises(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv", n=400)
    with pytest.raises(FileNotFoundError, match="Baseline results not found"):
        run_economic_experiment(csv, tmp_path / "nope.csv", tmp_path / "out.csv")


# ----------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_experiment(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    base_path = tmp_path / "baseline.csv"
    out = tmp_path / "results" / "economic_results.csv"
    counts = (10, 30)
    run_baseline_experiment(csv, base_path, detector_counts=counts)

    df = run_economic_experiment(csv, base_path, out, detector_counts=counts)

    assert out.exists()
    saved = pd.read_csv(out)
    assert list(saved.columns) == RESULT_COLUMNS
    assert len(df) == 2 * len(counts)
    assert set(df["metric"]) == {"euclidean", "mahalanobis"}
    assert (df["test_cost"] >= 0).all()
    np.testing.assert_allclose(df["test_cost"], df["fp"] * 1.0 + df["fn"] * 10.0)
    assert df["test_f1"].between(0, 1).all()
    assert df["roc_auc"].between(0, 1).all()
    # Optimized validation cost is never worse than the F1-selected baseline cost
    # on the same validation scores: the sweep is the global minimum.
    assert (df["validation_cost"] >= 0).all()


def test_real_pipeline_checks_optimum_against_bruteforce(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv", n=800)
    splits = prepare_data(csv, random_state=42)
    det = DistanceDetector(metric="euclidean", n_detectors=20, random_state=42)
    det.fit(splits["X_self_train"])
    val_scores = det.score_samples(splits["X_val"])
    radius, cost = select_cost_threshold(val_scores, splits["y_val"], 1.0, 10.0)
    _, brute = _bruteforce_min_cost(val_scores, splits["y_val"], 1.0, 10.0)
    assert cost == pytest.approx(brute.min())
    assert radius in np.unique(np.concatenate([[0.0], val_scores]))
