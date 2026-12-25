"""Repeated-split robustness of the core economic findings.

For each seed the data split, the StandardScaler and every detector are refitted
independently (random_state = seed). Each (metric, m) detector is fitted and
scored once per seed.

Selection (validation only):
- Economic: for each (metric, c_fn, beta), choose (m, radius) minimizing
  validation cost (c_fp=1, c_tp=0, c_detector=0) under alert rate <= beta.
  Ties resolve to smaller m.
- F1 baseline: per metric, choose m with the highest validation F1 at its
  F1-optimal radius. This baseline does not depend on c_fn or beta.

Evaluation: the selected economic and F1 configurations are applied to test data
without retuning. The best feasible trivial strategy is always-normal (always
feasible) or always-attack (feasible only when beta = 1).

Outputs:
- results/robustness_results.csv : one row per (seed, metric, c_fn, beta).
- results/robustness_summary.csv : mean, sample SD, median, min, max across
  seeds per (metric, c_fn, beta), plus capacity-violation frequency.

Usage:
    python robustness_experiment.py [--dataset PATH] [--output-results PATH]
                                    [--output-summary PATH]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import METRICS, labels_from_scores, select_threshold
from constrained_experiment import (
    build_sweep,
    capacity_metrics,
    select_constrained_from_sweep,
)
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from economic_cost import evaluate_cost

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_RESULTS = HERE / "results" / "robustness_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "robustness_summary.csv"
SEEDS = tuple(range(42, 52))
DETECTOR_COUNTS = (50, 100, 200, 500)
C_FP = 1.0
C_FNS = (1.0, 10.0, 100.0)
BETAS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
_TOL = 1e-12

RESULT_COLUMNS = [
    "seed",
    "metric",
    "c_fn",
    "beta",
    "econ_m",
    "econ_radius",
    "econ_validation_cost",
    "econ_test_cost",
    "econ_fpr",
    "econ_recall",
    "econ_alert_rate",
    "capacity_violation",
    "excess_alert_rate",
    "f1_m",
    "f1_radius",
    "f1_test_cost",
    "f1_fpr",
    "f1_recall",
    "f1_alert_rate",
    "normal_test_cost",
    "attack_test_cost",
    "best_trivial_cost",
    "savings_vs_f1",
    "savings_vs_f1_pct",
    "savings_vs_trivial",
    "savings_vs_trivial_pct",
    "recall_diff_vs_f1",
    "fpr_diff_vs_f1",
    "alert_diff_vs_f1",
]

AGG_COLUMNS = [
    "econ_test_cost",
    "f1_test_cost",
    "best_trivial_cost",
    "savings_vs_f1",
    "savings_vs_trivial",
    "econ_fpr",
    "econ_recall",
    "econ_alert_rate",
    "recall_diff_vs_f1",
    "fpr_diff_vs_f1",
    "alert_diff_vs_f1",
]


def _rates(pred, y):
    y = np.asarray(y).astype(int)
    n_neg = int(np.sum(y == 0))
    n_pos = int(np.sum(y == 1))
    fpr = float(np.sum((y == 0) & (pred == 1)) / n_neg) if n_neg else 0.0
    recall = float(np.sum((y == 1) & (pred == 1)) / n_pos) if n_pos else 0.0
    alert = float(pred.mean())
    return fpr, recall, alert


def _pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator > 0 else float("nan")


def run_seed_on_splits(
    splits,
    seed,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    c_fp=C_FP,
    c_fns=C_FNS,
    betas=BETAS,
):
    """Run one seed on prepared splits. Returns a DataFrame of selected rows."""
    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)
    n_att_test = int(np.sum(y_test == 1))
    n_norm_test = int(np.sum(y_test == 0))

    # Fit and score every detector configuration exactly once.
    configs = {}
    for metric in metrics:
        configs[metric] = []
        for m in detector_counts:
            det = DistanceDetector(metric=metric, n_detectors=m, random_state=seed)
            det.fit(splits["X_self_train"])
            val_scores = det.score_samples(splits["X_val"])
            test_scores = det.score_samples(splits["X_test"])
            f1_radius, f1_val = select_threshold(val_scores, y_val)
            configs[metric].append(
                {
                    "m": int(m),
                    "val": val_scores,
                    "test": test_scores,
                    "sweep": build_sweep(val_scores, y_val),
                    "f1_radius": f1_radius,
                    "f1_val": f1_val,
                }
            )

    rows = []
    for metric in metrics:
        cands = configs[metric]
        # F1-optimal baseline configuration: validation F1 only, ties to smaller m.
        f1_best = cands[0]
        for c in cands[1:]:
            if c["f1_val"] > f1_best["f1_val"]:
                f1_best = c
        f1_pred_test = labels_from_scores(f1_best["test"], f1_best["f1_radius"])
        f1_fpr, f1_recall, f1_alert = _rates(f1_pred_test, y_test)

        for c_fn in c_fns:
            f1_cost = evaluate_cost(y_test, f1_pred_test, c_fp, c_fn)["total_cost"]
            normal_cost = c_fn * n_att_test
            attack_cost = c_fp * n_norm_test

            for beta in betas:
                # Economic selection over m on validation cost under capacity.
                best = None
                for c in cands:
                    radius, val_cost, _ = select_constrained_from_sweep(
                        c["sweep"], c_fp, c_fn, beta
                    )
                    if best is None or val_cost < best["val_cost"]:
                        best = {"c": c, "radius": radius, "val_cost": val_cost}

                econ = best["c"]
                pred = labels_from_scores(econ["test"], best["radius"])
                econ_cost = evaluate_cost(y_test, pred, c_fp, c_fn)["total_cost"]
                econ_fpr, econ_recall, econ_alert = _rates(pred, y_test)
                violation, excess = capacity_metrics(econ_alert, beta)

                # Trivial strategies: always-attack alert rate is 1, so feasible only at beta=1.
                attack_feasible = 1.0 <= beta + _TOL
                feasible_costs = [normal_cost]
                if attack_feasible:
                    feasible_costs.append(attack_cost)
                best_trivial = min(feasible_costs)

                rows.append(
                    {
                        "seed": int(seed),
                        "metric": metric,
                        "c_fn": c_fn,
                        "beta": beta,
                        "econ_m": econ["m"],
                        "econ_radius": best["radius"],
                        "econ_validation_cost": best["val_cost"],
                        "econ_test_cost": econ_cost,
                        "econ_fpr": econ_fpr,
                        "econ_recall": econ_recall,
                        "econ_alert_rate": econ_alert,
                        "capacity_violation": violation,
                        "excess_alert_rate": excess,
                        "f1_m": f1_best["m"],
                        "f1_radius": f1_best["f1_radius"],
                        "f1_test_cost": f1_cost,
                        "f1_fpr": f1_fpr,
                        "f1_recall": f1_recall,
                        "f1_alert_rate": f1_alert,
                        "normal_test_cost": normal_cost,
                        "attack_test_cost": attack_cost if attack_feasible else float("nan"),
                        "best_trivial_cost": best_trivial,
                        "savings_vs_f1": f1_cost - econ_cost,
                        "savings_vs_f1_pct": _pct(f1_cost - econ_cost, f1_cost),
                        "savings_vs_trivial": best_trivial - econ_cost,
                        "savings_vs_trivial_pct": _pct(best_trivial - econ_cost, best_trivial),
                        "recall_diff_vs_f1": econ_recall - f1_recall,
                        "fpr_diff_vs_f1": econ_fpr - f1_fpr,
                        "alert_diff_vs_f1": econ_alert - f1_alert,
                    }
                )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def aggregate_results(rows):
    """Mean, sample SD, median, min and max across seeds per (metric, c_fn, beta)."""
    keys = ["metric", "c_fn", "beta"]
    g = rows.groupby(keys)
    stats = g[AGG_COLUMNS].agg(["mean", "std", "median", "min", "max"])
    stats.columns = [f"{col}_{stat}" for col, stat in stats.columns]
    stats = stats.reset_index()
    counts = g.agg(
        n_seeds=("seed", "count"),
        capacity_violations=("capacity_violation", "sum"),
    ).reset_index()
    out = counts.merge(stats, on=keys, how="left")
    out["capacity_violation_frequency"] = out["capacity_violations"] / out["n_seeds"]
    return out


def marginal_savings_per_pp(summary, c_fn):
    """Mean marginal savings vs F1 per additional capacity percentage point.

    For each metric, the mean savings across seeds is taken at each beta. The
    slope between adjacent betas is divided by the change in percentage points,
    then averaged over the adjacent pairs.
    """
    result = {}
    subset = summary[np.isclose(summary["c_fn"], c_fn)]
    for metric, grp in subset.groupby("metric"):
        grp = grp.sort_values("beta")
        savings = grp["savings_vs_f1_mean"].to_numpy(dtype=float)
        pp = grp["beta"].to_numpy(dtype=float) * 100.0
        slopes = np.diff(savings) / np.diff(pp)
        result[metric] = float(np.mean(slopes))
    return result


def run_robustness_experiment(
    csv_path=DEFAULT_DATASET,
    output_results=DEFAULT_OUTPUT_RESULTS,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    seeds=SEEDS,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    c_fns=C_FNS,
    betas=BETAS,
):
    """Run every seed independently, aggregate, and write both CSV files."""
    frames = []
    for seed in seeds:
        splits = prepare_data(csv_path, random_state=seed)
        frames.append(
            run_seed_on_splits(
                splits,
                seed,
                metrics=metrics,
                detector_counts=detector_counts,
                c_fns=c_fns,
                betas=betas,
            )
        )
    rows = pd.concat(frames, ignore_index=True)
    summary = aggregate_results(rows)
    for path, frame in ((output_results, rows), (output_summary, summary)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return rows, summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Repeated-split robustness analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-results", type=Path, default=DEFAULT_OUTPUT_RESULTS)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    rows, summary = run_robustness_experiment(
        args.dataset, args.output_results, args.output_summary
    )
    print(summary.to_string(index=False))
    for c_fn in C_FNS:
        print(f"c_fn={c_fn}: marginal savings per pp vs F1 = "
              f"{marginal_savings_per_pp(summary, c_fn)}")
    print(f"\nWrote {len(rows)} rows to {args.output_results}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
