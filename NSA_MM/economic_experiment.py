"""Cost-sensitive threshold optimization for distance-based anomaly detection.

For each (metric, detector count) configuration:
1. Fit DistanceDetector on normal training samples only (X_self_train).
2. Score validation and test samples once each.
3. Choose the radius that minimizes FP*c_fp + FN*c_fn on validation data only,
   using the rule attack if score > radius.
4. Evaluate the chosen radius on the test set.
5. Compare test cost with the F1-selected baseline radius for the same
   configuration (read from the baseline results CSV, then re-costed with the
   costs used here).

Usage:
    python economic_experiment.py [--dataset PATH] [--baseline PATH]
                                  [--output PATH] [--c-fp COST] [--c-fn COST]
"""

import argparse
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from baseline_experiment import (
    C_FN,
    C_FP,
    DETECTOR_COUNTS,
    METRICS,
    RANDOM_STATE,
    labels_from_scores,
)
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from economic_cost import evaluate_cost

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_BASELINE = HERE / "results" / "baseline_results.csv"
DEFAULT_OUTPUT = HERE / "results" / "economic_results.csv"

RESULT_COLUMNS = [
    "metric",
    "n_detectors",
    "radius",
    "validation_cost",
    "test_f1",
    "precision",
    "recall",
    "roc_auc",
    "average_precision",
    "tn",
    "fp",
    "fn",
    "tp",
    "test_cost",
    "baseline_radius",
    "baseline_test_cost",
    "savings",
    "savings_pct",
]


def _check_cost(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def select_cost_threshold(scores, y_true, c_fp=C_FP, c_fn=C_FN):
    """Return (radius, validation_cost) minimizing FP*c_fp + FN*c_fn.

    Candidate radii are 0 and every distinct score, found with one sorted sweep.
    Under the rule ``score > radius``, a candidate equal to a score never splits
    tied scores. Ties in cost resolve to the smallest radius.
    Extreme cases are covered: radius at the maximum score gives all-normal
    predictions, and radius 0 flags every positive-score sample as attack.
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
    c_fp = _check_cost("c_fp", c_fp)
    c_fn = _check_cost("c_fn", c_fn)

    y = y.astype(int)
    order = np.argsort(s_in, kind="mergesort")
    s = s_in[order]
    cum_pos = np.concatenate([[0], np.cumsum(y[order])])
    total_pos = int(cum_pos[-1])
    n = s.shape[0]

    candidates = np.unique(np.concatenate([[0.0], s]))
    n_le = np.searchsorted(s, candidates, side="right")  # scores <= radius
    fn = cum_pos[n_le]                                    # attacks not flagged
    fp = (n - n_le) - (total_pos - fn)                    # normals flagged
    cost = c_fp * fp + c_fn * fn

    best = int(np.argmin(cost))  # first minimum = smallest radius
    return float(candidates[best]), float(cost[best])


def compute_savings(baseline_cost, optimized_cost):
    """Return (absolute savings, percentage savings) relative to the baseline.

    Percentage is 0.0 when both costs are zero, and NaN when the baseline cost
    is zero but the optimized cost is positive (savings are undefined).
    """
    savings = float(baseline_cost) - float(optimized_cost)
    if baseline_cost == 0:
        pct = 0.0 if optimized_cost == 0 else float("nan")
    else:
        pct = 100.0 * savings / float(baseline_cost)
    return savings, pct


def _match_baseline_row(baseline_df, metric, m):
    rows = baseline_df[
        (baseline_df["metric"] == metric)
        & (baseline_df["n_detectors"].astype(int) == int(m))
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected exactly one baseline row for metric={metric!r}, "
            f"n_detectors={m}; found {len(rows)}"
        )
    return rows.iloc[0]


def run_economic_on_splits(
    splits,
    baseline_df,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=C_FP,
    c_fn=C_FN,
):
    """Run the cost-optimization grid on prepared splits.

    ``baseline_df`` must contain the F1-selected baseline rows (as written by
    ``baseline_experiment``) for every configuration in the grid. Only the
    baseline radius is taken from it; baseline test cost is recomputed with
    ``c_fp`` and ``c_fn``.
    """
    c_fp = _check_cost("c_fp", c_fp)
    c_fn = _check_cost("c_fn", c_fn)
    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)

    rows = []
    for metric in metrics:
        for m in detector_counts:
            base = _match_baseline_row(baseline_df, metric, m)

            detector = DistanceDetector(
                metric=metric, n_detectors=m, random_state=random_state
            )
            detector.fit(splits["X_self_train"])
            val_scores = detector.score_samples(splits["X_val"])
            test_scores = detector.score_samples(splits["X_test"])

            radius, _ = select_cost_threshold(val_scores, y_val, c_fp, c_fn)
            validation_cost = evaluate_cost(
                y_val, labels_from_scores(val_scores, radius), c_fp, c_fn
            )["total_cost"]

            test_pred = labels_from_scores(test_scores, radius)
            cost = evaluate_cost(y_test, test_pred, c_fp, c_fn)

            baseline_radius = float(base["radius"])
            baseline_cost = evaluate_cost(
                y_test, labels_from_scores(test_scores, baseline_radius), c_fp, c_fn
            )["total_cost"]
            savings, savings_pct = compute_savings(baseline_cost, cost["total_cost"])

            rows.append(
                {
                    "metric": metric,
                    "n_detectors": int(m),
                    "radius": radius,
                    "validation_cost": validation_cost,
                    "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
                    "precision": float(
                        precision_score(y_test, test_pred, zero_division=0)
                    ),
                    "recall": float(recall_score(y_test, test_pred, zero_division=0)),
                    "roc_auc": float(roc_auc_score(y_test, test_scores)),
                    "average_precision": float(
                        average_precision_score(y_test, test_scores)
                    ),
                    "tn": cost["tn"],
                    "fp": cost["fp"],
                    "fn": cost["fn"],
                    "tp": cost["tp"],
                    "test_cost": cost["total_cost"],
                    "baseline_radius": baseline_radius,
                    "baseline_test_cost": baseline_cost,
                    "savings": savings,
                    "savings_pct": savings_pct,
                }
            )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def run_economic_experiment(
    csv_path=DEFAULT_DATASET,
    baseline_path=DEFAULT_BASELINE,
    output_path=DEFAULT_OUTPUT,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=C_FP,
    c_fn=C_FN,
):
    """Load data and baseline results, run the grid, and write the CSV."""
    baseline_path = Path(baseline_path)
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Baseline results not found at {baseline_path}; run baseline_experiment first"
        )
    baseline_df = pd.read_csv(baseline_path)
    splits = prepare_data(csv_path, random_state=random_state)
    df = run_economic_on_splits(
        splits,
        baseline_df,
        metrics=metrics,
        detector_counts=detector_counts,
        random_state=random_state,
        c_fp=c_fp,
        c_fn=c_fn,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Cost-sensitive threshold optimization experiment."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Path to the UNSW-NB15 CSV file.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help="Path to the baseline results CSV.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Path of the economic results CSV to write.")
    parser.add_argument("--c-fp", type=float, default=C_FP,
                        help="Cost of one false positive.")
    parser.add_argument("--c-fn", type=float, default=C_FN,
                        help="Cost of one false negative.")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    df = run_economic_experiment(
        args.dataset,
        args.baseline,
        args.output,
        c_fp=args.c_fp,
        c_fn=args.c_fn,
    )
    print(df.to_string(index=False))
    print(f"\nWrote {len(df)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
