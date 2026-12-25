from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

import baseline_experiment as be
from baseline_experiment import (
    RESULT_COLUMNS,
    labels_from_scores,
    run_baseline_experiment,
    run_baseline_on_splits,
    select_threshold,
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
    path = _synthetic_csv(tmp_path_factory.mktemp("data") / "synthetic.csv")
    return prepare_data(path, random_state=42)


# ---------------------------------------------------------------- threshold rule
def test_labels_use_strict_greater_than_with_ties():
    scores = np.array([0.5, 0.5, 1.0, 0.2])
    np.testing.assert_array_equal(labels_from_scores(scores, 0.5), [0, 0, 1, 0])
    np.testing.assert_array_equal(labels_from_scores(scores, 0.49), [1, 1, 1, 0])
    np.testing.assert_array_equal(labels_from_scores(scores, 1.0), [0, 0, 0, 0])


def test_selected_radius_matches_bruteforce_f1_with_ties():
    scores = np.array([0.1, 0.1, 0.5, 0.5, 0.5, 0.9, 1.2, 1.2])
    y = np.array([0, 1, 1, 0, 1, 0, 1, 1])

    radius, val_f1 = select_threshold(scores, y)

    candidates = np.unique(np.concatenate([[0.0], scores]))
    brute = [
        f1_score(y, labels_from_scores(scores, r), zero_division=0)
        for r in candidates
    ]
    assert val_f1 == pytest.approx(max(brute))
    assert radius in candidates
    # The reported F1 equals sklearn F1 under the exact prediction rule.
    assert f1_score(y, labels_from_scores(scores, radius), zero_division=0) == (
        pytest.approx(val_f1)
    )


def test_tied_scores_are_never_split():
    scores = np.array([0.3, 0.7, 0.7, 0.7, 0.9])
    y = np.array([0, 1, 0, 1, 1])
    radius, _ = select_threshold(scores, y)
    pred = labels_from_scores(scores, radius)
    # All samples sharing score 0.7 receive the same label.
    assert len(set(pred[1:4])) == 1


def test_select_threshold_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="no attack"):
        select_threshold([0.1, 0.2], [0, 0])
    with pytest.raises(ValueError, match="non-negative"):
        select_threshold([-0.1, 0.2], [0, 1])
    with pytest.raises(ValueError, match="equal length"):
        select_threshold([0.1, 0.2], [0, 1, 1])
    with pytest.raises(ValueError, match="empty"):
        select_threshold([], [])
    with pytest.raises(ValueError, match="binary"):
        select_threshold([0.1, 0.2], [0, 2])


# --------------------------------------------------------- validation-only rule
def test_threshold_selection_uses_validation_data_only(synthetic_splits):
    kwargs = dict(metrics=("euclidean",), detector_counts=(20,))
    base = run_baseline_on_splits(synthetic_splits, **kwargs).iloc[0]

    tampered = dict(synthetic_splits)
    tampered["y_test"] = 1 - np.asarray(synthetic_splits["y_test"])
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) * 100.0
    changed = run_baseline_on_splits(tampered, **kwargs).iloc[0]

    # Validation-derived quantities are unchanged by test-set changes.
    assert changed["radius"] == base["radius"]
    assert changed["validation_f1"] == base["validation_f1"]
    assert changed["fit_time_s"] >= 0
    # Test-set metrics do change, confirming test data was actually used afterwards.
    assert changed["test_f1"] != base["test_f1"]


def test_radius_is_selected_on_validation_scores(synthetic_splits):
    from distance_detector import DistanceDetector

    det = DistanceDetector(metric="euclidean", n_detectors=20, random_state=42)
    det.fit(synthetic_splits["X_self_train"])
    val_scores = det.score_samples(synthetic_splits["X_val"])
    expected_radius, expected_f1 = select_threshold(
        val_scores, synthetic_splits["y_val"]
    )

    row = run_baseline_on_splits(
        synthetic_splits, metrics=("euclidean",), detector_counts=(20,)
    ).iloc[0]
    assert row["radius"] == pytest.approx(expected_radius)
    assert row["validation_f1"] == pytest.approx(expected_f1)


# --------------------------------------------------------- end-to-end synthetic
def test_end_to_end_synthetic_experiment(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    out = tmp_path / "results" / "baseline_results.csv"

    df = run_baseline_experiment(csv, out)

    assert out.exists()
    saved = pd.read_csv(out)
    assert list(saved.columns) == RESULT_COLUMNS
    assert len(df) == 8
    assert set(df["metric"]) == {"euclidean", "mahalanobis"}
    assert set(df["n_detectors"]) == {50, 100, 200, 500}
    assert (df["radius"] >= 0).all()
    assert df["roc_auc"].between(0, 1).all()
    assert df["test_f1"].between(0, 1).all()
    # Costs use c_fp=1 and c_fn=10.
    np.testing.assert_allclose(df["total_cost"], df["fp"] * 1.0 + df["fn"] * 10.0)
    np.testing.assert_allclose(
        df["cost_per_sample"], df["total_cost"] / (df["tn"] + df["fp"] + df["fn"] + df["tp"])
    )
    # Well-separated synthetic classes should be detected reasonably well.
    assert df["roc_auc"].max() > 0.8


def test_run_is_reproducible(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    a = run_baseline_experiment(
        csv, tmp_path / "a.csv", metrics=("euclidean",), detector_counts=(10, 30)
    )
    b = run_baseline_experiment(
        csv, tmp_path / "b.csv", metrics=("euclidean",), detector_counts=(10, 30)
    )
    timing = ["fit_time_s", "scoring_time_s"]
    pd.testing.assert_frame_equal(
        a.drop(columns=timing), b.drop(columns=timing)
    )


def test_default_paths_point_inside_nsa_mm():
    assert be.DEFAULT_OUTPUT == Path(be.__file__).resolve().parent / "results" / (
        "baseline_results.csv"
    )
    assert be.DEFAULT_DATASET.name == "UNSW_NB15.csv"
