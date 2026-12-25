import math

import numpy as np
import pandas as pd
import pytest

import extended_experiment as ee
from baseline_experiment import labels_from_scores
from constrained_experiment import build_sweep, run_constrained_on_splits
from data_preparation import prepare_data
from extended_cost import evaluate_extended_cost
from extended_experiment import (
    HORIZON,
    RESULT_COLUMNS,
    _benchmarks,
    normalized_objective,
    run_extended_experiment,
    run_extended_on_splits,
    select_detector_count,
    select_extended_threshold,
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
    path = _synthetic_csv(tmp_path_factory.mktemp("ext") / "data.csv")
    return prepare_data(path, random_state=42)


def _brute_extended(scores, y, c_fp, c_fn, c_tp, beta):
    n = len(y)
    candidates = np.unique(np.concatenate([[0.0], scores]))
    best = None
    for r in candidates:
        pred = labels_from_scores(scores, r)
        if pred.sum() / n > beta + 1e-12:
            continue
        cost = evaluate_extended_cost(y, pred, c_fp, c_fn, c_tp)["total_cost"]
        if best is None or cost < best[1] - 1e-12:
            best = (float(r), cost)
    return best


# ------------------------------------------------- extended threshold objective
def test_extended_threshold_matches_bruteforce():
    rng = np.random.default_rng(1)
    scores = np.round(rng.uniform(0, 2, 160), 1)  # heavy ties
    y = rng.integers(0, 2, 160)
    for c_tp in (0.0, 2.0, 5.0):
        for beta in (0.2, 0.5, 1.0):
            sweep = build_sweep(scores, y)
            radius, cost, alert = select_extended_threshold(sweep, 1.0, 10.0, c_tp, beta)
            ref_radius, ref_cost = _brute_extended(scores, y, 1.0, 10.0, c_tp, beta)
            assert alert <= beta + 1e-12
            assert cost == pytest.approx(ref_cost)
            assert radius == pytest.approx(ref_radius)


def test_response_cost_changes_threshold_choice():
    # With a high response cost, flagging true attacks is penalized, so the
    # optimum moves to a higher radius (fewer alerts).
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    y = np.array([0, 0, 1, 0, 1])
    sweep = build_sweep(scores, y)
    r_free, _, _ = select_extended_threshold(sweep, 1.0, 10.0, 0.0, 1.0)
    r_costly, _, _ = select_extended_threshold(sweep, 1.0, 10.0, 50.0, 1.0)
    assert r_costly >= r_free


# ---------------------------------------------------- operating cost and m
def test_operating_cost_affects_m_selection(synthetic_splits):
    full, summary = run_extended_on_splits(
        synthetic_splits,
        metrics=("euclidean",),
        detector_counts=(50, 500),
        c_tps=(0.0,),
        c_detectors=(0.0, 1000.0),
        betas=(1.0,),
    )
    free = summary[summary["c_detector"] == 0.0].iloc[0]
    costly = summary[summary["c_detector"] == 1000.0].iloc[0]
    # A large per-detector cost must select the smallest detector count.
    assert costly["n_detectors"] == 50
    # Free operation selects the m with the lowest classification objective.
    free_rows = full[(full["c_detector"] == 0.0)]
    best_m = free_rows.sort_values(
        ["validation_normalized_total", "n_detectors"]
    ).iloc[0]["n_detectors"]
    assert free["n_detectors"] == best_m


def test_m_selection_tie_breaks_to_smaller_m():
    rows = pd.DataFrame(
        [
            {"metric": "euclidean", "n_detectors": 200, "c_tp": 0.0,
             "c_detector": 0.0, "beta": 1.0, "validation_normalized_total": 0.1,
             "radius": 1.0},
            {"metric": "euclidean", "n_detectors": 50, "c_tp": 0.0,
             "c_detector": 0.0, "beta": 1.0, "validation_normalized_total": 0.1,
             "radius": 2.0},
        ]
    )
    chosen = select_detector_count(rows)
    assert chosen.iloc[0]["n_detectors"] == 50


# ----------------------------------------------------- horizon normalization
def test_horizon_normalization_known_values():
    cls, op_raw, op_norm, total = normalized_objective(
        fp_cost=10.0, fn_cost=20.0, tp_cost=5.0, n_split=100,
        n_detectors=4, c_detector=3.0, horizon=HORIZON,
    )
    assert cls == pytest.approx(0.35)
    assert op_raw == pytest.approx(12.0)
    assert op_norm == pytest.approx(12.0 / HORIZON)
    assert total == pytest.approx(0.35 + 12.0 / HORIZON)


def test_operating_term_uses_same_horizon_for_validation_and_test(synthetic_splits):
    full, _ = run_extended_on_splits(
        synthetic_splits,
        metrics=("euclidean",),
        detector_counts=(50,),
        c_tps=(0.0,),
        c_detectors=(5.0,),
        betas=(1.0,),
    )
    row = full.iloc[0]
    expected = 5.0 * 50 / HORIZON
    assert row["validation_operating_normalized"] == pytest.approx(expected)
    assert row["operating_normalized"] == pytest.approx(expected)
    assert row["operating_cost"] == pytest.approx(250.0)


def test_normalization_rejects_bad_horizon_and_split():
    with pytest.raises(ValueError):
        normalized_objective(1, 1, 1, 0, 1, 1.0)
    with pytest.raises(ValueError):
        normalized_objective(1, 1, 1, 10, 1, 1.0, horizon=0)


# ------------------------------------------------------ trivial benchmarks
def test_benchmarks_feasibility_and_values():
    y_val = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1])
    y_test = np.array([0, 1, 1, 0, 0, 1, 1, 0])
    n_att = int(np.sum(y_test == 1))
    n_norm = int(np.sum(y_test == 0))

    normal, attack, best = _benchmarks(y_val, y_test, 1.0, 10.0, 0.0, 0.6)
    assert normal == pytest.approx(10.0 * n_att / len(y_test))  # all attacks missed
    assert math.isnan(attack)                                   # alert rate 1 > 0.6
    assert best == pytest.approx(normal)

    normal, attack, best = _benchmarks(y_val, y_test, 1.0, 10.0, 2.0, 1.0)
    assert attack == pytest.approx((1.0 * n_norm + 2.0 * n_att) / len(y_test))
    assert best == pytest.approx(min(normal, attack))


# ------------------------------------------------------- validation-only
def test_selection_ignores_test_data(synthetic_splits):
    kwargs = dict(
        metrics=("euclidean",),
        detector_counts=(20, 40),
        c_tps=(0.0, 3.0),
        c_detectors=(0.0, 5.0),
        betas=(0.6,),
    )
    _, base = run_extended_on_splits(synthetic_splits, **kwargs)

    tampered = dict(synthetic_splits)
    tampered["y_test"] = 1 - np.asarray(synthetic_splits["y_test"])
    tampered["X_test"] = np.asarray(synthetic_splits["X_test"]) * 25.0
    _, changed = run_extended_on_splits(tampered, **kwargs)

    cols = ["metric", "c_tp", "c_detector", "beta", "n_detectors", "radius",
            "validation_normalized_total"]
    pd.testing.assert_frame_equal(
        base[cols].reset_index(drop=True), changed[cols].reset_index(drop=True)
    )


# ------------------------------------------------ equivalence to constrained
def test_equivalence_to_constrained_when_extras_are_zero(synthetic_splits):
    counts = (20, 40)
    betas = (0.4, 0.6, 1.0)
    _, ext_summary = run_extended_on_splits(
        synthetic_splits,
        metrics=("euclidean", "mahalanobis"),
        detector_counts=counts,
        c_fn=10.0,
        c_tps=(0.0,),
        c_detectors=(0.0,),
        betas=betas,
    )
    _, con_summary = run_constrained_on_splits(
        synthetic_splits,
        metrics=("euclidean", "mahalanobis"),
        detector_counts=counts,
        cost_ratios=(10.0,),
        betas=betas,
    )
    n_val = len(synthetic_splits["y_val"])
    merged = ext_summary.merge(
        con_summary, on=["metric", "beta"], suffixes=("_ext", "_con")
    )
    assert len(merged) == 6
    assert (merged["n_detectors_ext"] == merged["n_detectors_con"]).all()
    np.testing.assert_allclose(merged["radius_ext"], merged["radius_con"])
    np.testing.assert_allclose(
        merged["validation_normalized_total"] * n_val, merged["validation_cost"]
    )


# ------------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_run(tmp_path):
    csv = _synthetic_csv(tmp_path / "data.csv")
    full_path = tmp_path / "results" / "extended_results.csv"
    summary_path = tmp_path / "results" / "extended_summary.csv"

    full, summary = run_extended_experiment(csv, full_path, summary_path)

    saved_full = pd.read_csv(full_path)
    saved_summary = pd.read_csv(summary_path)
    assert list(saved_full.columns) == RESULT_COLUMNS
    assert len(saved_full) == 384
    assert len(saved_summary) == 96
    assert (saved_full["validation_alert_rate"] <= saved_full["beta"] + 1e-12).all()
    np.testing.assert_allclose(
        saved_full["operating_normalized"],
        saved_full["c_detector"] * saved_full["n_detectors"] / HORIZON,
    )
    for _, s in saved_summary.iterrows():
        group = saved_full[
            (saved_full["metric"] == s["metric"])
            & (saved_full["c_tp"] == s["c_tp"])
            & (saved_full["c_detector"] == s["c_detector"])
            & (saved_full["beta"] == s["beta"])
        ]
        assert s["validation_normalized_total"] == pytest.approx(
            group["validation_normalized_total"].min()
        )
