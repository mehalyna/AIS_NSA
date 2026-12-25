import numpy as np
import pandas as pd
import pytest

import robustness_experiment as rb
from data_preparation import prepare_data
from robustness_experiment import (
    RESULT_COLUMNS,
    aggregate_results,
    marginal_savings_per_pp,
    run_robustness_experiment,
    run_seed_on_splits,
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
def csv_path(tmp_path_factory):
    return _synthetic_csv(tmp_path_factory.mktemp("rob") / "data.csv")


@pytest.fixture(scope="module")
def splits42(csv_path):
    return prepare_data(csv_path, random_state=42)


SMALL = dict(
    metrics=("euclidean",),
    detector_counts=(10, 20),
    c_fns=(10.0,),
    betas=(0.2, 1.0),
)


# ------------------------------------------------------------ reproducibility
def test_same_seed_reproduces_identical_rows(splits42):
    a = run_seed_on_splits(splits42, 42, **SMALL)
    b = run_seed_on_splits(splits42, 42, **SMALL)
    pd.testing.assert_frame_equal(a, b)


def test_full_run_reproducible(csv_path, tmp_path):
    kw = dict(seeds=(1, 2), **SMALL)
    a, sa = run_robustness_experiment(csv_path, tmp_path / "a.csv", tmp_path / "as.csv", **kw)
    b, sb = run_robustness_experiment(csv_path, tmp_path / "b.csv", tmp_path / "bs.csv", **kw)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(sa, sb)


# ------------------------------------------------------- independent preprocessing
def test_preprocessing_and_detectors_refitted_per_seed(csv_path, monkeypatch):
    prep_seeds, det_seeds = [], []
    real_prepare = rb.prepare_data
    real_detector = rb.DistanceDetector

    def spy_prepare(path, random_state=42):
        prep_seeds.append(random_state)
        return real_prepare(path, random_state=random_state)

    class SpyDetector(real_detector):
        def __init__(self, *args, **kwargs):
            det_seeds.append(kwargs.get("random_state"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(rb, "prepare_data", spy_prepare)
    monkeypatch.setattr(rb, "DistanceDetector", SpyDetector)
    run_robustness_experiment(
        csv_path,
        csv_path.parent / "r.csv",
        csv_path.parent / "s.csv",
        seeds=(1, 2, 3),
        metrics=("euclidean",),
        detector_counts=(10,),
        c_fns=(10.0,),
        betas=(1.0,),
    )
    assert prep_seeds == [1, 2, 3]
    assert det_seeds == [1, 2, 3]


def test_scalers_differ_across_seeds(csv_path):
    s1 = prepare_data(csv_path, random_state=1)
    s2 = prepare_data(csv_path, random_state=2)
    assert not np.allclose(s1["scaler"].mean_, s2["scaler"].mean_)


def test_each_detector_fitted_once_per_seed(splits42, monkeypatch):
    calls = {"fit": 0}
    real = rb.DistanceDetector

    class Counting(real):
        def fit(self, X):
            calls["fit"] += 1
            return super().fit(X)

    monkeypatch.setattr(rb, "DistanceDetector", Counting)
    run_seed_on_splits(
        splits42,
        42,
        metrics=("euclidean", "mahalanobis"),
        detector_counts=(10, 20),
        c_fns=(1.0, 10.0, 100.0),
        betas=(0.2, 0.6, 1.0),
    )
    assert calls["fit"] == 4


# --------------------------------------------------------- validation-only selection
def test_selection_ignores_test_data(splits42):
    base = run_seed_on_splits(splits42, 42, **SMALL)

    tampered = dict(splits42)
    tampered["y_test"] = 1 - np.asarray(splits42["y_test"])
    tampered["X_test"] = np.asarray(splits42["X_test"]) * 30.0
    changed = run_seed_on_splits(tampered, 42, **SMALL)

    cols = ["econ_m", "econ_radius", "econ_validation_cost", "f1_m", "f1_radius"]
    pd.testing.assert_frame_equal(
        base[cols].reset_index(drop=True), changed[cols].reset_index(drop=True)
    )
    assert not np.allclose(base["econ_test_cost"], changed["econ_test_cost"])


# ------------------------------------------------------------------ paired diffs
def test_paired_savings_definitions(splits42):
    rows = run_seed_on_splits(splits42, 42, **SMALL)
    np.testing.assert_allclose(
        rows["savings_vs_f1"], rows["f1_test_cost"] - rows["econ_test_cost"]
    )
    np.testing.assert_allclose(
        rows["savings_vs_trivial"], rows["best_trivial_cost"] - rows["econ_test_cost"]
    )
    np.testing.assert_allclose(
        rows["recall_diff_vs_f1"], rows["econ_recall"] - rows["f1_recall"]
    )
    np.testing.assert_allclose(
        rows["fpr_diff_vs_f1"], rows["econ_fpr"] - rows["f1_fpr"]
    )


def test_trivial_feasibility_by_beta(splits42):
    rows = run_seed_on_splits(splits42, 42, **SMALL)
    below = rows[rows["beta"] < 1.0]
    at_one = rows[rows["beta"] == 1.0]
    assert below["attack_test_cost"].isna().all()
    assert at_one["attack_test_cost"].notna().all()
    np.testing.assert_allclose(
        rows["best_trivial_cost"],
        rows[["normal_test_cost", "attack_test_cost"]].min(axis=1, skipna=True),
    )


# -------------------------------------------------------------------- aggregation
def test_aggregation_known_values():
    rows = pd.DataFrame(
        {
            "seed": [1, 2, 3, 4],
            "metric": ["euclidean"] * 4,
            "c_fn": [10.0] * 4,
            "beta": [1.0] * 4,
            "capacity_violation": [0, 1, 0, 1],
        }
    )
    for col in rb.AGG_COLUMNS:
        rows[col] = [1.0, 2.0, 3.0, 4.0]
    out = aggregate_results(rows).iloc[0]
    assert out["savings_vs_f1_mean"] == pytest.approx(2.5)
    assert out["savings_vs_f1_median"] == pytest.approx(2.5)
    assert out["savings_vs_f1_min"] == pytest.approx(1.0)
    assert out["savings_vs_f1_max"] == pytest.approx(4.0)
    assert out["savings_vs_f1_std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert out["n_seeds"] == 4
    assert out["capacity_violations"] == 2
    assert out["capacity_violation_frequency"] == pytest.approx(0.5)


def test_marginal_savings_known_slope():
    summary = pd.DataFrame(
        {
            "metric": ["euclidean"] * 3,
            "c_fn": [10.0] * 3,
            "beta": [0.2, 0.4, 0.6],
            "savings_vs_f1_mean": [0.0, 10.0, 30.0],
        }
    )
    slopes = marginal_savings_per_pp(summary, 10.0)
    # Slopes: 10/20 = 0.5 and 20/20 = 1.0 per percentage point -> mean 0.75.
    assert slopes["euclidean"] == pytest.approx(0.75)


# ---------------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_run(csv_path, tmp_path):
    out_r = tmp_path / "results" / "robustness_results.csv"
    out_s = tmp_path / "results" / "robustness_summary.csv"
    rows, summary = run_robustness_experiment(
        csv_path,
        out_r,
        out_s,
        seeds=(1, 2),
        metrics=("euclidean", "mahalanobis"),
        detector_counts=(20, 40),
    )
    saved_rows = pd.read_csv(out_r)
    saved_summary = pd.read_csv(out_s)
    assert list(saved_rows.columns) == RESULT_COLUMNS
    assert len(saved_rows) == 2 * 2 * 3 * 6
    assert len(saved_summary) == 2 * 3 * 6
    assert (saved_rows["econ_alert_rate"] >= 0).all()
    assert set(saved_rows["seed"]) == {1, 2}
    assert (saved_summary["n_seeds"] == 2).all()
