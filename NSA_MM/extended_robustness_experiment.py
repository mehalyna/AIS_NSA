"""Repeated-split robustness of the extended economic findings.

For each seed the split, the StandardScaler and every detector are refitted
independently (random_state = seed). Each (metric, m) detector is fitted and
scored once per seed; all four scenarios reuse those scores and sweeps.

Scenarios (all selection on validation only, evaluation on test without retuning):
- A: detector scale. Empirical (non-reweighted) costs, beta=0.6, c_fp=1,
  c_fn=10, c_tp=3, c_detector in {0, 5, 10}.
- B: prevalence sensitivity. Prevalence-weighted expected costs, beta=0.1,
  c_fp=1, c_fn=10, c_tp=1, c_detector=5, p in {0.001,...,0.55}. Relative savings
  versus the best feasible trivial benchmark.
- C: break-even. Same costs as B, p on the 0.0005..0.02 grid (step 0.0001).
  Sign-change intervals of savings versus always-normal, on validation and test.
- D: budget and ROSI. Same costs as B, p=0.05, beta=0.1,
  B in {250,500,1000,2000,4000}. Always-normal is eligible.

Outputs:
- results/extended_robustness_results.csv : per-seed rows for every scenario
  (scenario column distinguishes them).
- results/extended_robustness_summary.csv : mean, SD, median, min, max and n
  per (scenario, group, variable). Indicator variables (0/1) average to a
  frequency.

Usage:
    python extended_robustness_experiment.py [--dataset PATH]
                                             [--output-results PATH]
                                             [--output-summary PATH]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import DETECTOR_COUNTS, METRICS, labels_from_scores
from break_even_experiment import (
    break_even_prevalence_grid,
    find_sign_changes,
)
from budget_experiment import budget_terms, select_budget_radius
from constrained_experiment import build_sweep
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from extended_cost import evaluate_extended_cost
from extended_experiment import select_extended_threshold
from prevalence_experiment import (
    _trivial_benchmarks,
    class_rates,
    expected_costs,
    select_prevalence_threshold,
)

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_RESULTS = HERE / "results" / "extended_robustness_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "extended_robustness_summary.csv"
SEEDS = tuple(range(42, 52))
N = 16467
_TOL = 1e-9

# Scenario A (empirical costs)
A_BETA = 0.6
A_C_FP, A_C_FN, A_C_TP = 1.0, 10.0, 3.0
A_CDS = (0.0, 5.0, 10.0)

# Scenarios B and C (prevalence model)
PREV_BETA = 0.1
PREV_C_FP, PREV_C_FN, PREV_C_TP, PREV_C_DET = 1.0, 10.0, 1.0, 5.0
B_PS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.55)

# Scenario D (budget)
D_P = 0.05
D_BUDGETS = (250.0, 500.0, 1000.0, 2000.0, 4000.0)

RESULT_COLUMNS = [
    "seed",
    "scenario",
    "metric",
    "c_detector",
    "prevalence",
    "budget",
    "selected_m",
    "decision",
    "radius",
    "validation_total_cost",
    "test_total_cost",
    "test_recall",
    "test_fpr",
    "test_alert_rate",
    "security_cost",
    "best_trivial_cost",
    "relative_savings_pct",
    "validation_savings",
    "test_savings",
    "net_benefit",
    "rosi",
    "budget_violation",
    "capacity_violation",
    "deployed",
    "detector_count_reduction",
    "recall_change_vs_cd0",
    "max_savings_at_p01",
    "argmax_prevalence",
    "midpoint_validation",
    "midpoint_test",
    "n_validation_crossings",
    "n_test_crossings",
    "has_validation_crossing",
    "has_test_crossing",
    "validation_intervals",
    "test_intervals",
]


def _fmt_intervals(intervals):
    if not intervals:
        return "none"
    return ";".join(f"[{lo:.4f},{hi:.4f}]" for lo, hi in intervals)


def crossing_summary(grid, val_savings, test_savings):
    """Sign-change summary for one metric and seed.

    The midpoint refers to the first crossing; it is NaN when no crossing exists.
    Multiple crossings are all counted and listed.
    """
    v_iv = find_sign_changes(grid, val_savings)
    t_iv = find_sign_changes(grid, test_savings)
    mid_v = (v_iv[0][0] + v_iv[0][1]) / 2 if v_iv else float("nan")
    mid_t = (t_iv[0][0] + t_iv[0][1]) / 2 if t_iv else float("nan")
    return {
        "midpoint_validation": mid_v,
        "midpoint_test": mid_t,
        "n_validation_crossings": len(v_iv),
        "n_test_crossings": len(t_iv),
        "has_validation_crossing": int(bool(v_iv)),
        "has_test_crossing": int(bool(t_iv)),
        "validation_intervals": _fmt_intervals(v_iv),
        "test_intervals": _fmt_intervals(t_iv),
    }


def _prev_select(sweep, n_pos, n_neg, p, c_fp, c_fn, c_tp, beta):
    """Prevalence-weighted sweep selection (same rule as select_prevalence_threshold)."""
    candidates, fp, fn, alerts, _ = sweep
    tp = alerts - fp
    fpr = fp / n_neg
    tpr = tp / n_pos
    cost = c_fp * (1.0 - p) * fpr + c_fn * p * (1.0 - tpr) + c_tp * p * tpr
    alert = (1.0 - p) * fpr + p * tpr
    feasible = alert <= beta + _TOL
    best = int(np.argmin(np.where(feasible, cost, np.inf)))
    return float(candidates[best]), float(cost[best])


def _scenario_a(configs, y_val, y_test):
    rows = []
    n_val, n_test = len(y_val), len(y_test)
    for metric, cands in configs.items():
        per_m = []
        for c in cands:
            radius, cls_cost, _ = select_extended_threshold(
                c["sweep"], A_C_FP, A_C_FN, A_C_TP, A_BETA
            )
            per_m.append((c, radius, cls_cost))
        chosen_by_cd = {}
        for cd in A_CDS:
            best = None
            for c, radius, cls_cost in per_m:
                v_total = cls_cost / n_val + cd * c["m"] / N
                if best is None or v_total < best["v_total"]:
                    best = {"c": c, "radius": radius, "v_total": v_total}
            c, radius = best["c"], best["radius"]
            pred = labels_from_scores(c["test"], radius)
            ev = evaluate_extended_cost(y_test, pred, A_C_FP, A_C_FN, A_C_TP, c["m"], cd)
            t_total = (ev["fp_cost"] + ev["fn_cost"] + ev["tp_cost"]) / n_test + ev["operating_cost"] / N
            denom = ev["tp"] + ev["fn"]
            recall = ev["tp"] / denom if denom > 0 else 0.0
            fpr_den = ev["tn"] + ev["fp"]
            chosen_by_cd[cd] = {
                "m": c["m"],
                "recall": recall,
                "row": {
                    "scenario": "A",
                    "metric": metric,
                    "c_detector": cd,
                    "selected_m": c["m"],
                    "radius": radius,
                    "validation_total_cost": best["v_total"],
                    "test_total_cost": t_total,
                    "test_recall": recall,
                    "test_fpr": ev["fp"] / fpr_den if fpr_den > 0 else 0.0,
                    "test_alert_rate": pred.mean(),
                },
            }
        base = chosen_by_cd[0.0]
        top = chosen_by_cd[10.0]
        top["row"]["detector_count_reduction"] = int(top["m"] < base["m"])
        top["row"]["recall_change_vs_cd0"] = top["recall"] - base["recall"]
        for cd in A_CDS:
            rows.append(chosen_by_cd[cd]["row"])
    return rows


def _scenario_b(configs, y_val, y_test, n_pos_v, n_neg_v, n_pos_t, n_neg_t):
    rows = []
    for metric, cands in configs.items():
        max_p, max_val = None, -np.inf
        for p in B_PS:
            best = None
            for c in cands:
                radius, cls_cost = _prev_select(
                    c["sweep"], n_pos_v, n_neg_v, p,
                    PREV_C_FP, PREV_C_FN, PREV_C_TP, PREV_BETA,
                )
                total = cls_cost + PREV_C_DET * c["m"] / N
                if best is None or total < best["total"]:
                    best = {"c": c, "radius": radius, "total": total}
            c, radius = best["c"], best["radius"]
            fpr, tpr = class_rates(c["test"], y_test, radius)
            parts = expected_costs(fpr, tpr, p, PREV_C_FP, PREV_C_FN, PREV_C_TP,
                                   PREV_C_DET, c["m"], N)
            _, _, best_trivial = _trivial_benchmarks(p, PREV_C_FP, PREV_C_FN, PREV_C_TP, PREV_BETA)
            rel = 100.0 * (best_trivial - parts["expected_cost"]) / best_trivial
            rows.append(
                {
                    "scenario": "B",
                    "metric": metric,
                    "prevalence": p,
                    "selected_m": c["m"],
                    "radius": radius,
                    "validation_total_cost": best["total"],
                    "test_total_cost": parts["expected_cost"],
                    "test_recall": tpr,
                    "test_fpr": fpr,
                    "test_alert_rate": parts["expected_alert_rate"],
                    "best_trivial_cost": best_trivial,
                    "relative_savings_pct": rel,
                }
            )
            if rel > max_val:
                max_p, max_val = p, rel
        rows.append(
            {
                "scenario": "B_max",
                "metric": metric,
                "max_savings_at_p01": int(np.isclose(max_p, 0.1)),
                "argmax_prevalence": max_p,
            }
        )
    return rows


def _scenario_c(configs, y_val, y_test, n_pos_v, n_neg_v, n_pos_t, n_neg_t, grid):
    rows = []
    for metric, cands in configs.items():
        val_sav, test_sav = [], []
        for p in grid:
            normal = expected_costs(0.0, 0.0, p, PREV_C_FP, PREV_C_FN, PREV_C_TP,
                                    PREV_C_DET, 0, N)["expected_cost"]
            best = None
            for c in cands:
                radius, cls_cost = _prev_select(
                    c["sweep"], n_pos_v, n_neg_v, p,
                    PREV_C_FP, PREV_C_FN, PREV_C_TP, PREV_BETA,
                )
                total = cls_cost + PREV_C_DET * c["m"] / N
                if best is None or total < best["total"]:
                    best = {"c": c, "radius": radius, "total": total}
            c, radius = best["c"], best["radius"]
            fpr, tpr = class_rates(c["test"], y_test, radius)
            t_cost = expected_costs(fpr, tpr, p, PREV_C_FP, PREV_C_FN, PREV_C_TP,
                                    PREV_C_DET, c["m"], N)["expected_cost"]
            v_sav = normal - best["total"]
            te_sav = normal - t_cost
            val_sav.append(v_sav)
            test_sav.append(te_sav)
            rows.append(
                {
                    "scenario": "C_curve",
                    "metric": metric,
                    "prevalence": float(p),
                    "selected_m": c["m"],
                    "radius": radius,
                    "validation_total_cost": best["total"],
                    "test_total_cost": t_cost,
                    "validation_savings": v_sav,
                    "test_savings": te_sav,
                }
            )
        summary = crossing_summary(np.asarray(grid), np.asarray(val_sav), np.asarray(test_sav))
        rows.append({"scenario": "C", "metric": metric, **summary})
    return rows


def _scenario_d(configs, y_val, y_test, n_pos_v, n_neg_v):
    rows = []
    for metric, cands in configs.items():
        for budget in D_BUDGETS:
            normal_total = N * D_P * PREV_C_FN
            best = {"decision": "always_normal", "m": 0, "total": normal_total,
                    "radius": float("nan"), "c": None}
            for c in cands:
                chosen = select_budget_radius(
                    c["sweep"], n_neg_v, n_pos_v, D_P, c["m"], budget, PREV_BETA,
                    PREV_C_FP, PREV_C_FN, PREV_C_TP, PREV_C_DET, N,
                )
                if chosen is None:
                    continue
                radius, _, _, total = chosen
                if total < best["total"]:
                    best = {"decision": "detector", "m": c["m"], "total": total,
                            "radius": radius, "c": c}
            if best["decision"] == "detector":
                fpr, tpr = class_rates(best["c"]["test"], y_test, best["radius"])
                terms = budget_terms(fpr, tpr, D_P, best["m"], PREV_C_FP, PREV_C_FN,
                                     PREV_C_TP, PREV_C_DET, N)
            else:
                fpr, tpr = 0.0, 0.0
                terms = budget_terms(0.0, 0.0, D_P, 0, PREV_C_FP, PREV_C_FN,
                                     PREV_C_TP, PREV_C_DET, N)
            rows.append(
                {
                    "scenario": "D",
                    "metric": metric,
                    "budget": budget,
                    "decision": best["decision"],
                    "selected_m": best["m"],
                    "radius": best["radius"],
                    "validation_total_cost": best["total"],
                    "test_total_cost": terms["total_cost"],
                    "test_recall": tpr,
                    "test_fpr": fpr,
                    "test_alert_rate": terms["alert_rate"],
                    "security_cost": terms["security_cost"],
                    "net_benefit": terms["net_benefit"],
                    "rosi": terms["rosi"],
                    "budget_violation": int(terms["security_cost"] > budget + _TOL),
                    "capacity_violation": int(terms["alert_rate"] > PREV_BETA + _TOL),
                    "deployed": int(best["decision"] == "detector"),
                }
            )
    return rows


def run_seed_on_splits(
    splits,
    seed,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    grid=None,
):
    """Run all four scenarios for one seed. Each detector is fitted once."""
    if grid is None:
        grid = break_even_prevalence_grid()
    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)
    n_pos_v, n_neg_v = int(np.sum(y_val == 1)), int(np.sum(y_val == 0))
    n_pos_t, n_neg_t = int(np.sum(y_test == 1)), int(np.sum(y_test == 0))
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
    rows += _scenario_a(configs, y_val, y_test)
    rows += _scenario_b(configs, y_val, y_test, n_pos_v, n_neg_v, n_pos_t, n_neg_t)
    rows += _scenario_c(configs, y_val, y_test, n_pos_v, n_neg_v, n_pos_t, n_neg_t, grid)
    rows += _scenario_d(configs, y_val, y_test, n_pos_v, n_neg_v)
    for r in rows:
        r["seed"] = int(seed)
    out = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    return out


SUMMARY_SPEC = {
    "A": (["metric", "c_detector"],
          ["selected_m", "test_total_cost", "test_recall",
           "detector_count_reduction", "recall_change_vs_cd0"]),
    "B": (["metric", "prevalence"], ["relative_savings_pct", "selected_m", "test_total_cost"]),
    "B_max": (["metric"], ["max_savings_at_p01"]),
    "C": (["metric"], ["midpoint_validation", "midpoint_test",
                       "has_validation_crossing", "has_test_crossing",
                       "n_validation_crossings", "n_test_crossings"]),
    "C_curve": (["metric", "prevalence"], ["validation_savings", "test_savings"]),
    "D": (["metric", "budget"], ["net_benefit", "rosi", "deployed",
                                 "budget_violation", "capacity_violation", "selected_m"]),
}


def aggregate_extended(results):
    """Long-form summary: n, mean, SD, median, min, max per (scenario, group, variable).

    NaN values are excluded. Indicator variables (0/1) give frequencies as means.
    """
    rows = []
    for scenario, (group_cols, value_cols) in SUMMARY_SPEC.items():
        sub = results[results["scenario"] == scenario]
        if sub.empty:
            continue
        for key, grp in sub.groupby(group_cols, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            group_label = ";".join(f"{c}={v}" for c, v in zip(group_cols, key))
            for var in value_cols:
                if var not in grp.columns:
                    continue
                vals = pd.to_numeric(grp[var], errors="coerce").dropna()
                n = int(vals.size)
                rows.append(
                    {
                        "scenario": scenario,
                        "group": group_label,
                        "variable": var,
                        "n": n,
                        "mean": float(vals.mean()) if n else float("nan"),
                        "sd": float(vals.std(ddof=1)) if n > 1 else float("nan"),
                        "median": float(vals.median()) if n else float("nan"),
                        "min": float(vals.min()) if n else float("nan"),
                        "max": float(vals.max()) if n else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def run_extended_robustness_experiment(
    csv_path=DEFAULT_DATASET,
    output_results=DEFAULT_OUTPUT_RESULTS,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    seeds=SEEDS,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    grid=None,
):
    """Run every seed independently, aggregate, and write both CSV files."""
    frames = []
    for seed in seeds:
        splits = prepare_data(csv_path, random_state=seed)
        frames.append(
            run_seed_on_splits(splits, seed, metrics=metrics,
                               detector_counts=detector_counts, grid=grid)
        )
    results = pd.concat(frames, ignore_index=True).reindex(columns=RESULT_COLUMNS)
    summary = aggregate_extended(results)
    for path, frame in ((output_results, results), (output_summary, summary)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return results, summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extended robustness analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-results", type=Path, default=DEFAULT_OUTPUT_RESULTS)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    results, summary = run_extended_robustness_experiment(
        args.dataset, args.output_results, args.output_summary
    )
    print(f"Wrote {len(results)} rows to {args.output_results}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
