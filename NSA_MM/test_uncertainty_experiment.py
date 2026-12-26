import numpy as np
import pandas as pd
import pytest

import uncertainty_experiment as ue
from baseline_experiment import labels_from_scores
from constrained_experiment import build_sweep
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from uncertainty_experiment import (
    NOMINAL,
    NOMINAL_INDEX,
    RESULT_COLUMNS,
    SCENARIOS,
    aggregate_uncertainty,
    build_candidates,
    run_uncertainty_experiment,
    run_uncertainty_on_splits,
    scenario_alert,
    scenario_cost,
    select_policies_and_oracles,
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
    return _synthetic_csv(tmp_path_factory.mktemp("unc") / "data.csv")


@pytest.fixture(scope="module")
def splits42(csv_path):
    return prepare_data(csv_path, random_state=42)


def _configs(splits, metric="euclidean", counts=(20, 40), seed=42):
    y_val = np.asarray(splits["y_val"]).astype(int)
    out = []
    for m in counts:
        det = DistanceDetector(metric=metric, n_detectors=m, random_state=seed)
        det.fit(splits["X_self_train"])
        out.append({"m": m, "sweep": build_sweep(det.score_samples(splits["X_val"]), y_val)})
    return out, y_val


# ----------------------------------------------------------- objective functions
def test_scenario_cost_formula_known_values():
    # fpr=0.2, tpr=0.6, p=0.1, c_fn=10, m=4 at N=16467
    got = scenario_cost(0.2, 0.6, 4, 0.1, 10.0)
    expected = 16467 * (1.0 * 0.9 * 0.2 + 10.0 * 0.1 * 0.4 + 1.0 * 0.1 * 0.6) + 5.0 * 4
    assert got == pytest.approx(expected)


def test_always_normal_cost_and_alert():
    for p, c_fn in SCENARIOS:
        assert scenario_cost(0.0, 0.0, 0, p, c_fn) == pytest.approx(16467 * p * c_fn)
        assert scenario_alert(0.0, 0.0, p) == 0.0


def test_scenario_alert_formula():
    assert scenario_alert(0.2, 0.6, 0.1) == pytest.approx(0.9 * 0.2 + 0.1 * 0.6)


# ---------------------------------------------------------- common feasible domain
def test_domain_is_exactly_the_all_scenario_feasible_set(splits42):
    configs, y_val = _configs(splits42)
    cand = build_candidates(configs, y_val)
    feasible = (cand["alert"] <= ue.BETA + 1e-9).all(axis=0)
    assert set(cand["domain"].tolist()) == set(np.nonzero(feasible)[0].tolist())
    assert cand["domain"][0] == 0  # always-normal is eligible


def test_always_normal_is_in_every_domain(splits42):
    configs, y_val = _configs(splits42)
    cand = build_candidates(configs, y_val)
    assert 0 in cand["domain"]
    assert cand["m"][0] == 0


# ------------------------------------------------------------------- oracle regret
def test_oracle_regret_is_zero_and_policy_regret_is_cost_minus_oracle(splits42):
    configs, y_val = _configs(splits42)
    cand = build_candidates(configs, y_val)
    selected, oracle_idx, oracle_val = select_policies_and_oracles(cand)
    for s in range(len(SCENARIOS)):
        # Oracle regret against itself is zero by construction.
        assert cand["cost"][s, oracle_idx[s]] == pytest.approx(oracle_val[s])
    for name, idx in selected.items():
        regrets = cand["cost"][:, idx] - oracle_val
        assert np.all(regrets >= -1e-9)  # validation oracle is a lower bound on the domain


def test_validation_regret_is_nonnegative_in_domain(splits42):
    configs, y_val = _configs(splits42)
    cand = build_candidates(configs, y_val)
    _, _, oracle_val = select_policies_and_oracles(cand)
    dom = cand["domain"]
    regrets = cand["cost"][:, dom] - oracle_val[:, None]
    assert (regrets >= -1e-9).all()


# ------------------------------------------------- fixed policy across scenarios
def test_policy_uses_one_fixed_configuration_across_scenarios(splits42):
    rows = run_uncertainty_on_splits(splits42, 42, metrics=("euclidean",),
                                     detector_counts=(20, 40))
    for policy in ("nominal", "mean", "minimax_regret"):
        sub = rows[rows["policy"] == policy]
        assert sub["selected_m"].nunique() == 1
        assert sub["radius"].nunique() == 1
        assert len(sub) == len(SCENARIOS)


# --------------------------------------------------------- validation-only selection
def test_selection_ignores_test_data(splits42):
    kwargs = dict(metrics=("euclidean",), detector_counts=(20, 40))
    base = run_uncertainty_on_splits(splits42, 42, **kwargs)
    tampered = dict(splits42)
    tampered["y_test"] = 1 - np.asarray(splits42["y_test"])
    tampered["X_test"] = np.asarray(splits42["X_test"]) * 30.0
    changed = run_uncertainty_on_splits(tampered, 42, **kwargs)
    cols = ["policy", "scenario_p", "scenario_c_fn", "selected_m", "radius", "validation_cost"]
    a = base[cols].reset_index(drop=True)
    b = changed[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(base["test_cost"], changed["test_cost"])


# ----------------------------------------------------------- negative test regret
def test_negative_test_regret_is_not_clipped(splits42):
    rows = run_uncertainty_on_splits(splits42, 42, metrics=("euclidean",),
                                     detector_counts=(20, 40))
    # Regrets are recorded as cost minus oracle cost, without clipping.
    recomputed = rows["test_cost"] - rows["test_oracle_cost"]
    np.testing.assert_allclose(rows["test_regret"], recomputed)
    # The sign is not forced: any negative value must be preserved.
    assert (rows["test_regret"] >= rows["test_regret"].min()).all()
    negative = rows[rows["test_regret"] < 0]
    if not negative.empty:
        assert (negative["test_regret"] < 0).all()


def test_aggregate_paired_differences_and_known_values():
    results = pd.DataFrame(
        {
            "seed": [1, 1, 1, 1, 2, 2, 2, 2],
            "metric": ["euclidean"] * 8,
            "policy": ["nominal", "nominal", "mean", "mean"] * 2,
            "is_nominal": [1, 0, 1, 0] * 2,
            "test_cost": [10.0, 20.0, 12.0, 30.0, 14.0, 24.0, 16.0, 36.0],
            "test_regret": [0.0, 1.0, 1.0, 2.0, 0.0, 2.0, 1.0, 3.0],
            "capacity_violation": [0, 1, 0, 0, 0, 0, 0, 1],
            "deployed": [1] * 8,
        }
    )
    summary = aggregate_uncertainty(results)
    mean_row = summary[summary["policy"] == "mean"].iloc[0]
    # Per-seed mean_cost: seed1 mean(12,30)=21, nominal mean(10,20)=15 -> diff 6.
    # Seed2: mean(16,36)=26, nominal mean(14,24)=19 -> diff 7. Average diff = 6.5.
    assert mean_row["diff_mean_cost_vs_nominal"] == pytest.approx(6.5)
    assert mean_row["n_seeds"] == 2


# -------------------------------------------------------------- shared fits
def test_each_detector_fitted_once_per_seed(splits42, monkeypatch):
    calls = {"fit": 0}
    real = ue.DistanceDetector

    class Counting(real):
        def fit(self, X):
            calls["fit"] += 1
            return super().fit(X)

    monkeypatch.setattr(ue, "DistanceDetector", Counting)
    run_uncertainty_on_splits(splits42, 42, metrics=("euclidean", "mahalanobis"),
                              detector_counts=(20, 40))
    assert calls["fit"] == 4


# ------------------------------------------------------------------- end-to-end
def test_end_to_end_synthetic_run(csv_path, tmp_path):
    out_r = tmp_path / "results" / "uncertainty_results.csv"
    out_s = tmp_path / "results" / "uncertainty_summary.csv"
    results, summary = run_uncertainty_experiment(
        csv_path, out_r, out_s, seeds=(1, 2), metrics=("euclidean",),
        detector_counts=(20, 40),
    )
    saved = pd.read_csv(out_r)
    saved_summary = pd.read_csv(out_s)
    assert list(saved.columns) == RESULT_COLUMNS
    # 2 seeds x 1 metric x 4 policy rows x 9 scenarios.
    assert len(saved) == 2 * 1 * 4 * 9
    assert len(saved_summary) == 1 * 4
    assert int(saved["is_nominal"].sum()) == 2 * 1 * 4
