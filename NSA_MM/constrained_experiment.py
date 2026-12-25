"""Alert-capacity-constrained economic optimization.

For each (metric, detector count) configuration the detector is fitted and
scored once. For each cost pair (c_fp=1, c_fn) and alert-capacity limit beta,
the radius minimizing validation cost is chosen among radii whose validation
alert rate (FP+TP)/N does not exceed beta. Radius rule: attack if score > radius.
The radius is then applied unchanged to the test set, where capacity violations
are recorded rather than corrected.

Per (metric, cost ratio, beta), the detector count m is selected by validation
cost (ties resolved to the smaller m). Each row is also compared against the
unconstrained, validation-selected configuration for the same metric and ratio.

Outputs:
- results/constrained_results.csv : every (metric, m, ratio, beta) row.
- results/constrained_summary.csv : validation-selected m per (metric, ratio, beta).

Usage:
    python constrained_experiment.py [--dataset PATH] [--output-full PATH]
                                     [--output-summary PATH] [--c-fp COST]
                                     [--ratios R1,R2,...] [--betas B1,B2,...]
"""

import argparse
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import DETECTOR_COUNTS, METRICS, RANDOM_STATE, labels_from_scores
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from economic_cost import evaluate_cost
from economic_experiment import select_cost_threshold

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_FULL = HERE / "results" / "constrained_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "constrained_summary.csv"
DEFAULT_C_FP = 1.0
DEFAULT_RATIOS = (2.0, 10.0, 50.0)
DEFAULT_BETAS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
_TOL = 1e-12

RESULT_COLUMNS = [
    "metric",
    "n_detectors",
    "c_fp",
    "c_fn",
    "cost_ratio",
    "beta",
    "radius",
    "validation_cost",
    "validation_alert_rate",
    "test_cost",
    "tn",
    "fp",
    "fn",
    "tp",
    "fpr",
    "recall",
    "precision",
    "test_alert_rate",
    "capacity_violation",
    "excess_alert_rate",
    "unconstrained_m",
    "unconstrained_test_cost",
    "cost_delta",
    "cost_delta_pct",
]


def _check_cost(name, value, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {bound}")
    return value


def _check_beta(beta):
    if isinstance(beta, (bool, np.bool_)) or not isinstance(beta, numbers.Real):
        raise ValueError("beta must be a real number")
    beta = float(beta)
    if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be finite and within [0, 1]")
    return beta


def build_sweep(scores, y_true):
    """Sorted-score sweep over candidate radii 0 and every distinct score.

    Returns (candidates, fp, fn, alerts, n) where, for each candidate radius r:
    ``alerts`` counts samples with score > r, ``fn`` attacks with score <= r,
    and ``fp`` normals with score > r. Ties always share one side of a radius.
    """
    s_in = np.asarray(scores, dtype=float)
    y = np.asarray(y_true)
    if s_in.ndim != 1 or y.ndim != 1 or s_in.shape[0] != y.shape[0]:
        raise ValueError("scores and y_true must be 1-D arrays of equal length")
    if s_in.shape[0] == 0:
        raise ValueError("scores must not be empty")
    if not np.isfinite(s_in).all() or (s_in < 0).any():
        raise ValueError("scores must be finite and non-negative")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels 0 and 1")

    y = y.astype(int)
    order = np.argsort(s_in, kind="mergesort")
    s = s_in[order]
    cum_pos = np.concatenate([[0], np.cumsum(y[order])])
    total_pos = int(cum_pos[-1])
    n = s.shape[0]

    candidates = np.unique(np.concatenate([[0.0], s]))
    n_le = np.searchsorted(s, candidates, side="right")
    fn = cum_pos[n_le]
    alerts = n - n_le
    tp = total_pos - fn
    fp = alerts - tp
    return candidates, fp, fn, alerts, n


def select_constrained_from_sweep(sweep, c_fp, c_fn, beta):
    """Pick the minimum-cost feasible radius from a precomputed sweep.

    Feasible means validation alert rate (FP+TP)/N <= beta. The candidate
    radius equal to the maximum score yields zero alerts, so the always-normal
    strategy is always feasible. Ties in cost resolve to the smallest radius.
    Returns (radius, validation_cost, validation_alert_rate).
    """
    candidates, fp, fn, alerts, n = sweep
    cost = c_fp * fp + c_fn * fn
    feasible = alerts <= beta * n + _TOL
    masked = np.where(feasible, cost, np.inf)
    best = int(np.argmin(masked))  # first minimum = smallest feasible radius
    return float(candidates[best]), float(cost[best]), float(alerts[best] / n)


def select_constrained_threshold(scores, y_true, c_fp, c_fn, beta):
    """Validated wrapper: returns (radius, validation_cost, validation_alert_rate)."""
    c_fp = _check_cost("c_fp", c_fp)
    c_fn = _check_cost("c_fn", c_fn)
    beta = _check_beta(beta)
    sweep = build_sweep(scores, y_true)
    return select_constrained_from_sweep(sweep, c_fp, c_fn, beta)


def capacity_metrics(test_alert_rate, beta):
    """Return (capacity_violation, excess_alert_rate) for a test alert rate."""
    excess = max(0.0, float(test_alert_rate) - float(beta))
    violation = int(float(test_alert_rate) > float(beta) + _TOL)
    return violation, excess


def _rates(tn, fp, fn, tp):
    negatives = tn + fp
    positives_pred = tp + fp
    positives_true = tp + fn
    fpr = fp / negatives if negatives > 0 else 0.0
    precision = tp / positives_pred if positives_pred > 0 else 0.0
    recall = tp / positives_true if positives_true > 0 else 0.0
    return float(fpr), float(precision), float(recall)


def select_best_per_group(df, group_cols, cost_col="validation_cost"):
    """Lowest validation cost per group; ties resolve to smaller n_detectors."""
    ordered = df.sort_values(
        group_cols + [cost_col, "n_detectors"], kind="mergesort"
    )
    best = ordered.groupby(group_cols, as_index=False, sort=False).head(1)
    return best.sort_values(group_cols, kind="mergesort").reset_index(drop=True)


def run_constrained_on_splits(
    splits,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    cost_ratios=DEFAULT_RATIOS,
    betas=DEFAULT_BETAS,
):
    """Run the constrained grid. Returns (full_df, summary_df)."""
    c_fp = _check_cost("c_fp", c_fp, positive=True)
    ratios = [_check_cost("cost ratio", r) for r in cost_ratios]
    limits = [_check_beta(b) for b in betas]
    if not ratios or not limits:
        raise ValueError("at least one cost ratio and one beta are required")

    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)
    n_test = y_test.shape[0]

    rows = []
    unconstrained = []
    for metric in metrics:
        for m in detector_counts:
            detector = DistanceDetector(
                metric=metric, n_detectors=m, random_state=random_state
            )
            detector.fit(splits["X_self_train"])
            val_scores = detector.score_samples(splits["X_val"])
            test_scores = detector.score_samples(splits["X_test"])
            sweep = build_sweep(val_scores, y_val)

            for ratio in ratios:
                c_fn = ratio * c_fp

                # Unconstrained reference for this (metric, m, ratio).
                unc_radius, _ = select_cost_threshold(val_scores, y_val, c_fp, c_fn)
                unc_val = evaluate_cost(
                    y_val, labels_from_scores(val_scores, unc_radius), c_fp, c_fn
                )["total_cost"]
                unc_test = evaluate_cost(
                    y_test, labels_from_scores(test_scores, unc_radius), c_fp, c_fn
                )["total_cost"]
                unconstrained.append(
                    {
                        "metric": metric,
                        "n_detectors": int(m),
                        "c_fn": float(c_fn),
                        "validation_cost": unc_val,
                        "test_cost": unc_test,
                    }
                )

                for beta in limits:
                    radius, val_cost, val_alert = select_constrained_from_sweep(
                        sweep, c_fp, c_fn, beta
                    )
                    test_pred = labels_from_scores(test_scores, radius)
                    cost = evaluate_cost(y_test, test_pred, c_fp, c_fn)
                    fpr, precision, recall = _rates(
                        cost["tn"], cost["fp"], cost["fn"], cost["tp"]
                    )
                    test_alert = (cost["tp"] + cost["fp"]) / n_test
                    violation, excess = capacity_metrics(test_alert, beta)

                    rows.append(
                        {
                            "metric": metric,
                            "n_detectors": int(m),
                            "c_fp": c_fp,
                            "c_fn": float(c_fn),
                            "cost_ratio": float(ratio),
                            "beta": beta,
                            "radius": radius,
                            "validation_cost": val_cost,
                            "validation_alert_rate": val_alert,
                            "test_cost": cost["total_cost"],
                            "tn": cost["tn"],
                            "fp": cost["fp"],
                            "fn": cost["fn"],
                            "tp": cost["tp"],
                            "fpr": fpr,
                            "recall": recall,
                            "precision": precision,
                            "test_alert_rate": test_alert,
                            "capacity_violation": violation,
                            "excess_alert_rate": excess,
                        }
                    )

    full = pd.DataFrame(rows)
    unc = select_best_per_group(
        pd.DataFrame(unconstrained), ["metric", "c_fn"]
    ).rename(columns={"n_detectors": "unconstrained_m", "test_cost": "unconstrained_test_cost"})
    full = full.merge(
        unc[["metric", "c_fn", "unconstrained_m", "unconstrained_test_cost"]],
        on=["metric", "c_fn"],
        how="left",
        validate="many_to_one",
    )
    full["cost_delta"] = full["test_cost"] - full["unconstrained_test_cost"]
    full["cost_delta_pct"] = [
        (100.0 * d / base) if base > 0 else (0.0 if d == 0 else float("nan"))
        for d, base in zip(full["cost_delta"], full["unconstrained_test_cost"])
    ]
    full = full[RESULT_COLUMNS]

    summary = select_best_per_group(full, ["metric", "c_fn", "beta"])
    return full, summary


def run_constrained_experiment(
    csv_path=DEFAULT_DATASET,
    output_full=DEFAULT_OUTPUT_FULL,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    cost_ratios=DEFAULT_RATIOS,
    betas=DEFAULT_BETAS,
):
    """Load data, run the constrained grid, and write both CSV files."""
    splits = prepare_data(csv_path, random_state=random_state)
    full, summary = run_constrained_on_splits(
        splits,
        metrics=metrics,
        detector_counts=detector_counts,
        random_state=random_state,
        c_fp=c_fp,
        cost_ratios=cost_ratios,
        betas=betas,
    )
    for path, frame in ((output_full, full), (output_summary, summary)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return full, summary


def _parse_floats(text):
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        raise ValueError("at least one value is required")
    return tuple(float(p) for p in parts)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Alert-capacity-constrained economic optimization."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Path to the UNSW-NB15 CSV file.")
    parser.add_argument("--output-full", type=Path, default=DEFAULT_OUTPUT_FULL,
                        help="Path of the full results CSV.")
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY,
                        help="Path of the summary CSV.")
    parser.add_argument("--c-fp", type=float, default=DEFAULT_C_FP,
                        help="False-positive cost.")
    parser.add_argument("--ratios", type=str,
                        default=",".join(str(r) for r in DEFAULT_RATIOS),
                        help="Comma-separated c_fn/c_fp ratios.")
    parser.add_argument("--betas", type=str,
                        default=",".join(str(b) for b in DEFAULT_BETAS),
                        help="Comma-separated alert-capacity limits in [0, 1].")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    full, summary = run_constrained_experiment(
        args.dataset,
        args.output_full,
        args.output_summary,
        c_fp=args.c_fp,
        cost_ratios=_parse_floats(args.ratios),
        betas=_parse_floats(args.betas),
    )
    print(summary.to_string(index=False))
    print(f"\nWrote {len(full)} rows to {args.output_full}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
