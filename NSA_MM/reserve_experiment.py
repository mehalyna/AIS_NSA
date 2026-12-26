"""Capacity and budget safety margins (reserves).

Each reserve tightens the constraint used for optimization, while violations
are evaluated against the original limit on test data.

Scenario A (capacity reserve): empirical costs (c_fp=1, c_fn=10, c_tp=0,
c_detector=0). Validation selection minimizes cost subject to alert rate <=
beta - delta. Violations are alert rate > beta on test.

Scenario B (budget reserve): prevalence p=0.05, beta=0.1, N=16467, c_fp=1,
c_fn=10, c_tp=1, c_detector=5. Validation selection minimizes total cost subject
to security cost <= B*(1-rho) and the original capacity constraint. Always-normal
is eligible and wins ties. Violations are security > B on test. Capacity
violations are recorded separately.

Each reserve is compared with zero reserve for the same seed, metric and original
limit, giving paired per-seed additional costs.

Outputs:
- results/reserve_results.csv : per-seed rows for both scenarios.
- results/reserve_summary.csv : aggregated rows per (scenario, metric, limit, reserve).

Usage:
    python reserve_experiment.py [--dataset PATH] [--output-results PATH]
                                 [--output-summary PATH]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import DETECTOR_COUNTS, METRICS, labels_from_scores
from constrained_experiment import build_sweep, select_constrained_from_sweep
from budget_experiment import budget_terms, select_budget_radius
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from economic_cost import evaluate_cost
from prevalence_experiment import class_rates

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_RESULTS = HERE / "results" / "reserve_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "reserve_summary.csv"
SEEDS = tuple(range(42, 52))
N = 16467
_TOL = 1e-9

# Scenario A
A_BETAS = (0.1, 0.2, 0.4)
A_DELTAS = (0.0, 0.0025, 0.005, 0.01, 0.02)
A_C_FP, A_C_FN = 1.0, 10.0

# Scenario B
B_P = 0.05
B_BETA = 0.1
B_BUDGETS = (500.0, 1000.0)
B_RHOS = (0.0, 0.025, 0.05, 0.1, 0.2)
B_C_FP, B_C_FN, B_C_TP, B_C_DET = 1.0, 10.0, 1.0, 5.0

RESULT_COLUMNS = [
    "seed",
    "scenario",
    "metric",
    "original_limit",
    "reserve",
    "effective_limit",
    "decision",
    "selected_m",
    "radius",
    "validation_cost",
    "test_cost",
    "additional_cost_vs_zero",
    "alert_rate",
    "security_cost",
    "recall",
    "fpr",
    "violation",
    "excess",
    "capacity_violation",
    "net_benefit",
    "deployed",
]

SUMMARY_COLUMNS = [
    "scenario",
    "metric",
    "original_limit",
    "reserve",
    "n_seeds",
    "violation_frequency",
    "max_excess",
    "mean_test_cost",
    "mean_additional_cost",
    "sd_additional_cost",
    "deployment_frequency",
    "mean_net_benefit",
    "capacity_violation_frequency",
    "mean_selected_m",
]


def violation_flags(value, limit):
    """Return (violation 0/1, excess) of ``value`` against the original ``limit``."""
    return int(value > limit + _TOL), max(0.0, float(value) - float(limit))


def _rates(pred, y):
    n_neg = int(np.sum(y == 0))
    n_pos = int(np.sum(y == 1))
    fpr = float(np.sum((y == 0) & (pred == 1)) / n_neg) if n_neg else 0.0
    recall = float(np.sum((y == 1) & (pred == 1)) / n_pos) if n_pos else 0.0
    return fpr, recall, float(pred.mean())


def run_reserve_on_splits(
    splits,
    seed,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    a_betas=A_BETAS,
    a_deltas=A_DELTAS,
    b_budgets=B_BUDGETS,
    b_rhos=B_RHOS,
):
    """Run both reserve scenarios for one seed. Each detector is fitted once."""
    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)
    n_pos_v, n_neg_v = int(np.sum(y_val == 1)), int(np.sum(y_val == 0))
    if min(n_pos_v, n_neg_v) == 0:
        raise ValueError("validation split must contain both classes")

    configs = {}
    for metric in metrics:
        configs[metric] = []
        for m in detector_counts:
            det = DistanceDetector(metric=metric, n_detectors=m, random_state=seed)
            det.fit(splits["X_self_train"])
            val_scores = det.score_samples(splits["X_val"])
            test_scores = det.score_samples(splits["X_test"])
            configs[metric].append(
                {"m": int(m), "test": test_scores, "sweep": build_sweep(val_scores, y_val)}
            )

    rows = []
    for metric in metrics:
        cands = configs[metric]

        # Scenario A: capacity reserve (empirical costs).
        for beta in a_betas:
            for delta in a_deltas:
                beff = beta - delta
                best = None
                for c in cands:
                    radius, val_cost, _ = select_constrained_from_sweep(
                        c["sweep"], A_C_FP, A_C_FN, beff
                    )
                    if best is None or val_cost < best["val_cost"]:
                        best = {"c": c, "radius": radius, "val_cost": val_cost}
                pred = labels_from_scores(best["c"]["test"], best["radius"])
                cost = evaluate_cost(y_test, pred, A_C_FP, A_C_FN)["total_cost"]
                fpr, recall, alert = _rates(pred, y_test)
                viol, excess = violation_flags(alert, beta)
                rows.append(
                    {
                        "seed": int(seed),
                        "scenario": "A",
                        "metric": metric,
                        "original_limit": beta,
                        "reserve": delta,
                        "effective_limit": beff,
                        "decision": "detector",
                        "selected_m": best["c"]["m"],
                        "radius": best["radius"],
                        "validation_cost": best["val_cost"],
                        "test_cost": cost,
                        "alert_rate": alert,
                        "recall": recall,
                        "fpr": fpr,
                        "violation": viol,
                        "excess": excess,
                    }
                )

        # Scenario B: budget reserve (prevalence model, always-normal eligible).
        normal_total = N * B_P * B_C_FN
        for budget in b_budgets:
            for rho in b_rhos:
                beff = budget * (1.0 - rho)
                best = {"decision": "always_normal", "m": 0, "total": normal_total,
                        "radius": float("nan"), "c": None}
                for c in cands:
                    chosen = select_budget_radius(
                        c["sweep"], n_neg_v, n_pos_v, B_P, c["m"], beff, B_BETA,
                        B_C_FP, B_C_FN, B_C_TP, B_C_DET, N,
                    )
                    if chosen is None:
                        continue
                    radius, _, _, total = chosen
                    if total < best["total"]:
                        best = {"decision": "detector", "m": c["m"], "total": total,
                                "radius": radius, "c": c}
                if best["decision"] == "detector":
                    fpr, tpr = class_rates(best["c"]["test"], y_test, best["radius"])
                    terms = budget_terms(fpr, tpr, B_P, best["m"], B_C_FP, B_C_FN,
                                         B_C_TP, B_C_DET, N)
                else:
                    fpr, tpr = 0.0, 0.0
                    terms = budget_terms(0.0, 0.0, B_P, 0, B_C_FP, B_C_FN, B_C_TP,
                                         B_C_DET, N)
                viol, excess = violation_flags(terms["security_cost"], budget)
                cap_viol, _ = violation_flags(terms["alert_rate"], B_BETA)
                rows.append(
                    {
                        "seed": int(seed),
                        "scenario": "B",
                        "metric": metric,
                        "original_limit": budget,
                        "reserve": rho,
                        "effective_limit": beff,
                        "decision": best["decision"],
                        "selected_m": best["m"],
                        "radius": best["radius"],
                        "validation_cost": best["total"],
                        "test_cost": terms["total_cost"],
                        "alert_rate": terms["alert_rate"],
                        "security_cost": terms["security_cost"],
                        "recall": tpr,
                        "fpr": fpr,
                        "violation": viol,
                        "excess": excess,
                        "capacity_violation": cap_viol,
                        "net_benefit": terms["net_benefit"],
                        "deployed": int(best["decision"] == "detector"),
                    }
                )

    out = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    return _add_paired_costs(out)


def _add_paired_costs(frame):
    """Additional cost of each reserve relative to zero reserve, paired by seed."""
    zero_key = ["seed", "scenario", "metric", "original_limit"]
    zero = frame[frame["reserve"] == 0.0][zero_key + ["test_cost"]].rename(
        columns={"test_cost": "_zero_cost"}
    )
    merged = frame.merge(zero, on=zero_key, how="left", validate="many_to_one")
    frame = frame.copy()
    frame["additional_cost_vs_zero"] = merged["test_cost"].to_numpy() - merged["_zero_cost"].to_numpy()
    return frame


def aggregate_reserve(results):
    """Summary per (scenario, metric, original limit, reserve)."""
    keys = ["scenario", "metric", "original_limit", "reserve"]
    rows = []
    for key, grp in results.groupby(keys, sort=True):
        scenario = key[0]
        add = grp["additional_cost_vs_zero"].astype(float)
        row = dict(zip(keys, key))
        row.update(
            {
                "n_seeds": int(len(grp)),
                "violation_frequency": float(grp["violation"].mean()),
                "max_excess": float(grp["excess"].max()),
                "mean_test_cost": float(grp["test_cost"].mean()),
                "mean_additional_cost": float(add.mean()),
                "sd_additional_cost": float(add.std(ddof=1)) if len(add) > 1 else float("nan"),
                "deployment_frequency": (
                    float(grp["deployed"].mean()) if scenario == "B" else float("nan")
                ),
                "mean_net_benefit": (
                    float(grp["net_benefit"].mean()) if scenario == "B" else float("nan")
                ),
                "capacity_violation_frequency": (
                    float(grp["capacity_violation"].mean()) if scenario == "B" else float("nan")
                ),
                "mean_selected_m": float(grp["selected_m"].mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=SUMMARY_COLUMNS)


def run_reserve_experiment(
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
            run_reserve_on_splits(splits, seed, metrics=metrics,
                                  detector_counts=detector_counts)
        )
    results = pd.concat(frames, ignore_index=True)
    summary = aggregate_reserve(results)
    for path, frame in ((output_results, results), (output_summary, summary)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return results, summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Capacity and budget reserve analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-results", type=Path, default=DEFAULT_OUTPUT_RESULTS)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    results, summary = run_reserve_experiment(
        args.dataset, args.output_results, args.output_summary
    )
    print(summary.to_string(index=False))
    print(f"\nWrote {len(results)} rows to {args.output_results}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
