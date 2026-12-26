"""Robust optimization under economic parameter uncertainty.

Nine equally weighted scenarios: p in {0.01, 0.05, 0.1} x c_fn in {5, 10, 20}.
Nominal scenario: p=0.05, c_fn=10. Fixed costs: c_fp=1, c_tp=1, c_detector=5,
beta=0.1, horizon N=16467. Expected cost of a configuration in scenario s:

    cost_s = N*(c_fp*(1-p)*FPR + c_fn*p*(1-TPR) + c_tp*p*TPR) + c_detector*m

Expected alert rate: (1-p)*FPR + p*TPR, which must stay <= beta in every scenario.

Candidate domain (per metric): the always-normal decision plus every (m, radius)
for m in the detector grid, restricted to configurations that are capacity-
feasible in all nine scenarios on validation. All policies and scenario-specific
oracles use this same domain.

Policies (validation only, one fixed (m, radius) per metric and seed):
- nominal: minimize validation cost at the nominal scenario.
- mean: minimize validation cost averaged over the nine scenarios.
- minimax_regret: minimize the worst validation regret, where regret is the
  cost minus the scenario-specific validation oracle cost.
- oracle (reference): per scenario, the validation-optimal configuration.

Evaluation: policies and oracles are applied unchanged to test data. Regret
on test is policy cost minus the test cost of the validation-selected oracle
for the same scenario. Regrets are not clipped and may be negative.

Outputs:
- results/uncertainty_results.csv : one row per (seed, metric, policy, scenario).
- results/uncertainty_summary.csv : per (metric, policy), averaged over seeds.

Usage:
    python uncertainty_experiment.py [--dataset PATH] [--output-results PATH]
                                     [--output-summary PATH]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import DETECTOR_COUNTS, METRICS, labels_from_scores
from constrained_experiment import build_sweep
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from prevalence_experiment import class_rates

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_RESULTS = HERE / "results" / "uncertainty_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "uncertainty_summary.csv"
SEEDS = tuple(range(42, 52))
N = 16467
BETA = 0.1
C_FP, C_TP, C_DET = 1.0, 1.0, 5.0
P_GRID = (0.01, 0.05, 0.1)
CFN_GRID = (5.0, 10.0, 20.0)
SCENARIOS = tuple((p, c) for p in P_GRID for c in CFN_GRID)
NOMINAL = (0.05, 10.0)
NOMINAL_INDEX = SCENARIOS.index(NOMINAL)
POLICIES = ("nominal", "mean", "minimax_regret")
_TOL = 1e-9

RESULT_COLUMNS = [
    "seed",
    "metric",
    "policy",
    "scenario_p",
    "scenario_c_fn",
    "is_nominal",
    "selected_m",
    "radius",
    "validation_cost",
    "validation_regret",
    "test_cost",
    "test_oracle_cost",
    "test_regret",
    "test_alert_rate",
    "capacity_violation",
    "deployed",
]


# ---------------------------------------------------------------- objectives
def scenario_cost(fpr, tpr, m, p, c_fn):
    """Expected total cost over horizon N (vectorized over fpr/tpr/m)."""
    return N * (C_FP * (1.0 - p) * fpr + c_fn * p * (1.0 - tpr) + C_TP * p * tpr) + C_DET * m


def scenario_alert(fpr, tpr, p):
    """Expected alert rate (1-p)*FPR + p*TPR."""
    return (1.0 - p) * fpr + p * tpr


def build_candidates(configs, y_val, scenarios=SCENARIOS, beta=BETA):
    """Candidate arrays for one metric and their common feasible domain.

    The first candidate is always-normal (m=0). Detector candidates follow in
    ascending m and ascending radius, so argmin ties resolve deterministically.
    Returns a dict with per-candidate arrays and the domain indices.
    """
    n_pos = int(np.sum(y_val == 1))
    n_neg = int(np.sum(y_val == 0))
    m_list, fpr_list, tpr_list, cfg_list, rad_list = [0], [0.0], [0.0], [None], [np.nan]
    for ci, c in enumerate(configs):
        cand, fp, _, alerts, _ = c["sweep"]
        tp = alerts - fp
        m_list.extend([c["m"]] * len(cand))
        fpr_list.extend(list(fp / n_neg))
        tpr_list.extend(list(tp / n_pos))
        cfg_list.extend([ci] * len(cand))
        rad_list.extend(list(cand))
    m_arr = np.asarray(m_list, dtype=float)
    fpr_arr = np.asarray(fpr_list, dtype=float)
    tpr_arr = np.asarray(tpr_list, dtype=float)

    cost = np.stack([scenario_cost(fpr_arr, tpr_arr, m_arr, p, c) for p, c in scenarios])
    alert = np.stack([scenario_alert(fpr_arr, tpr_arr, p) for p, _ in scenarios])
    feasible = (alert <= beta + _TOL).all(axis=0)
    domain = np.nonzero(feasible)[0]
    return {
        "m": m_arr,
        "fpr": fpr_arr,
        "tpr": tpr_arr,
        "cfg": cfg_list,
        "radius": rad_list,
        "cost": cost,
        "alert": alert,
        "domain": domain,
    }


def select_policies_and_oracles(cand):
    """Return the validation-selected candidate index for each policy and oracle."""
    dom = cand["domain"]
    cost_dom = cand["cost"][:, dom]                              # (S, D)
    oracle_pos = np.argmin(cost_dom, axis=1)                     # per scenario
    oracle_idx = dom[oracle_pos]
    oracle_cost = cost_dom[np.arange(cost_dom.shape[0]), oracle_pos]

    nominal_pos = int(np.argmin(cost_dom[NOMINAL_INDEX]))
    mean_pos = int(np.argmin(cost_dom.mean(axis=0)))
    regret_dom = cost_dom - oracle_cost[:, None]
    minimax_pos = int(np.argmin(regret_dom.max(axis=0)))

    selected = {
        "nominal": int(dom[nominal_pos]),
        "mean": int(dom[mean_pos]),
        "minimax_regret": int(dom[minimax_pos]),
    }
    return selected, oracle_idx, oracle_cost


def _test_profile(cand, idx, configs_test, y_test):
    """Test-set fpr/tpr for one candidate index, using its configuration."""
    cfg = cand["cfg"][idx]
    if cfg is None:
        return 0.0, 0.0
    radius = cand["radius"][idx]
    return class_rates(configs_test[cfg], y_test, radius)


def run_uncertainty_on_splits(splits, seed, metrics=METRICS, detector_counts=DETECTOR_COUNTS):
    """Run the uncertainty analysis for one seed. Each detector is fitted once."""
    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)
    if min(int(np.sum(y_val == 1)), int(np.sum(y_val == 0))) == 0:
        raise ValueError("validation split must contain both classes")

    rows = []
    for metric in metrics:
        configs, configs_test = [], []
        for m in detector_counts:
            det = DistanceDetector(metric=metric, n_detectors=m, random_state=seed)
            det.fit(splits["X_self_train"])
            val_scores = det.score_samples(splits["X_val"])
            test_scores = det.score_samples(splits["X_test"])
            configs.append({"m": int(m), "sweep": build_sweep(val_scores, y_val)})
            configs_test.append(test_scores)

        cand = build_candidates(configs, y_val)
        selected, oracle_idx, oracle_val = select_policies_and_oracles(cand)

        # Oracle test costs per scenario (each oracle evaluated on test).
        oracle_test = {}
        for s, idx in enumerate(oracle_idx):
            oracle_test.setdefault(int(idx), None)
        for idx in set(oracle_test) | set(selected.values()):
            fpr_t, tpr_t = _test_profile(cand, idx, configs_test, y_test)
            m = cand["m"][idx]
            oracle_test[idx] = {
                "cost": np.array([scenario_cost(fpr_t, tpr_t, m, p, c)
                                  for p, c in SCENARIOS]),
                "alert": np.array([scenario_alert(fpr_t, tpr_t, p) for p, _ in SCENARIOS]),
            }
        oracle_cost_test = np.array([oracle_test[int(oracle_idx[s])]["cost"][s]
                                     for s in range(len(SCENARIOS))])

        for policy, idx in list(selected.items()) + [("oracle", None)]:
            for s, (p, c_fn) in enumerate(SCENARIOS):
                if idx is None:
                    ci = int(oracle_idx[s])
                    val_cost = float(oracle_val[s])
                else:
                    ci = idx
                    val_cost = float(cand["cost"][s, idx])
                test_cost = float(oracle_test[ci]["cost"][s])
                test_alert = float(oracle_test[ci]["alert"][s])
                test_oracle = float(oracle_cost_test[s])
                rows.append(
                    {
                        "seed": int(seed),
                        "metric": metric,
                        "policy": policy,
                        "scenario_p": p,
                        "scenario_c_fn": c_fn,
                        "is_nominal": int((p, c_fn) == NOMINAL),
                        "selected_m": int(cand["m"][ci]),
                        "radius": cand["radius"][ci],
                        "validation_cost": val_cost,
                        "validation_regret": val_cost - float(oracle_val[s]),
                        "test_cost": test_cost,
                        "test_oracle_cost": test_oracle,
                        "test_regret": test_cost - test_oracle,
                        "test_alert_rate": test_alert,
                        "capacity_violation": int(test_alert > BETA + _TOL),
                        "deployed": int(cand["m"][ci] > 0),
                    }
                )
    return pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)


def aggregate_uncertainty(results):
    """Per (metric, policy): per-seed statistics averaged across seeds, with paired
    differences versus the nominal policy computed per seed."""
    per_seed = []
    for (seed, metric, policy), grp in results.groupby(["seed", "metric", "policy"]):
        nominal_row = grp[grp["is_nominal"] == 1]
        per_seed.append(
            {
                "seed": seed,
                "metric": metric,
                "policy": policy,
                "mean_cost": grp["test_cost"].mean(),
                "worst_cost": grp["test_cost"].max(),
                "mean_regret": grp["test_regret"].mean(),
                "max_regret": grp["test_regret"].max(),
                "nominal_cost": float(nominal_row["test_cost"].iloc[0]),
                "violation_frequency": grp["capacity_violation"].mean(),
                "deployment_frequency": grp["deployed"].mean(),
            }
        )
    ps = pd.DataFrame(per_seed)
    nominal = ps[ps["policy"] == "nominal"].set_index(["seed", "metric"])
    ps = ps.set_index(["seed", "metric"])
    for col in ("mean_cost", "worst_cost", "mean_regret"):
        ps[f"diff_{col}_vs_nominal"] = ps[col] - nominal[col].reindex(ps.index)
    ps = ps.reset_index()

    out = []
    for (metric, policy), grp in ps.groupby(["metric", "policy"], sort=True):
        row = {"metric": metric, "policy": policy, "n_seeds": int(len(grp))}
        for col in ("mean_cost", "worst_cost", "mean_regret", "max_regret",
                    "nominal_cost", "violation_frequency", "deployment_frequency"):
            row[col] = float(grp[col].mean())
        for col in ("diff_mean_cost_vs_nominal", "diff_worst_cost_vs_nominal",
                    "diff_mean_regret_vs_nominal"):
            src = {"diff_mean_cost_vs_nominal": "diff_mean_cost_vs_nominal",
                   "diff_worst_cost_vs_nominal": "diff_worst_cost_vs_nominal",
                   "diff_mean_regret_vs_nominal": "diff_mean_regret_vs_nominal"}[col]
            vals = grp[src] if src in grp.columns else None
            row[col] = float(vals.mean()) if vals is not None else float("nan")
            row["sd_" + col] = float(vals.std(ddof=1)) if vals is not None and len(vals) > 1 else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def run_uncertainty_experiment(
    csv_path=DEFAULT_DATASET,
    output_results=DEFAULT_OUTPUT_RESULTS,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    seeds=SEEDS,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
):
    """Run every seed independently, aggregate, and write both CSV files."""
    frames = []
    for seed in seeds:
        splits = prepare_data(csv_path, random_state=seed)
        frames.append(
            run_uncertainty_on_splits(splits, seed, metrics=metrics,
                                      detector_counts=detector_counts)
        )
    results = pd.concat(frames, ignore_index=True)
    summary = aggregate_uncertainty(results)
    for path, frame in ((output_results, results), (output_summary, summary)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return results, summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Robust optimization under uncertainty.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-results", type=Path, default=DEFAULT_OUTPUT_RESULTS)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    results, summary = run_uncertainty_experiment(
        args.dataset, args.output_results, args.output_summary
    )
    print(summary.to_string(index=False))
    print(f"\nWrote {len(results)} rows to {args.output_results}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
