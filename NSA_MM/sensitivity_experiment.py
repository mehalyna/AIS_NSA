"""Cost-ratio sensitivity analysis for distance-based anomaly detection.

Each (metric, detector count) configuration is fitted and scored once. For each
cost ratio c_fn / c_fp, the radius minimizing validation cost is selected and
then evaluated on test data. F1-based baseline radii (selected on validation
data) are re-costed under each ratio. Trivial always-normal and always-attack
strategies are costed on the test set.

Outputs:
- results/sensitivity_results.csv : every (ratio, metric, m) row.
- results/sensitivity_summary.csv : best configuration per (ratio, metric),
  chosen by validation cost with deterministic tie-breaking.

Usage:
    python sensitivity_experiment.py [--dataset PATH] [--output-full PATH]
                                     [--output-summary PATH] [--c-fp COST]
                                     [--ratios R1,R2,...]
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
    DETECTOR_COUNTS,
    METRICS,
    RANDOM_STATE,
    labels_from_scores,
    select_threshold,
)
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from economic_cost import evaluate_cost
from economic_experiment import compute_savings, select_cost_threshold

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_FULL = HERE / "results" / "sensitivity_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "sensitivity_summary.csv"
DEFAULT_C_FP = 1.0
DEFAULT_RATIOS = (0.5, 1, 2, 5, 10, 25, 50, 100)

RESULT_COLUMNS = [
    "metric",
    "n_detectors",
    "c_fp",
    "c_fn",
    "cost_ratio",
    "radius",
    "validation_cost",
    "test_cost",
    "baseline_radius",
    "baseline_test_cost",
    "savings",
    "savings_pct",
    "tn",
    "fp",
    "fn",
    "tp",
    "test_f1",
    "precision",
    "recall",
    "fpr",
    "alert_rate",
    "always_normal_cost",
    "always_attack_cost",
    "best_trivial_cost",
]


def _check_positive_cost(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _check_nonneg_cost(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def cost_ratios_from_string(text):
    """Parse a comma-separated list of cost ratios, e.g. '0.5,1,10'."""
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        raise ValueError("at least one cost ratio is required")
    return tuple(_check_nonneg_cost("cost ratio", float(p)) for p in parts)


def rate_metrics(tn, fp, fn, tp):
    """Return (FPR, alert rate). FPR is 0.0 when there are no normal samples."""
    n = tn + fp + fn + tp
    negatives = tn + fp
    fpr = fp / negatives if negatives > 0 else 0.0
    alert_rate = (tp + fp) / n if n > 0 else 0.0
    return float(fpr), float(alert_rate)


def trivial_strategy_costs(y_true, c_fp, c_fn):
    """Return (always-normal cost, always-attack cost) on ``y_true``."""
    y = np.asarray(y_true).astype(int)
    n_attack = int(np.sum(y == 1))
    n_normal = int(np.sum(y == 0))
    return float(c_fn * n_attack), float(c_fp * n_normal)


def select_best_configurations(df):
    """Pick one row per (c_fn, metric) by lowest validation cost.

    Ties on validation cost are broken by smaller ``n_detectors``, so the
    result is deterministic. Test columns are never used for selection.
    """
    ordered = df.sort_values(
        ["c_fn", "metric", "validation_cost", "n_detectors"], kind="mergesort"
    )
    best = ordered.groupby(["c_fn", "metric"], as_index=False, sort=False).head(1)
    return best.sort_values(["c_fn", "metric"], kind="mergesort").reset_index(drop=True)


def run_sensitivity_on_splits(
    splits,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    cost_ratios=DEFAULT_RATIOS,
):
    """Run the sensitivity grid. Returns (full_df, summary_df)."""
    c_fp = _check_positive_cost("c_fp", c_fp)
    ratios = [_check_nonneg_cost("cost ratio", r) for r in cost_ratios]
    if not ratios:
        raise ValueError("at least one cost ratio is required")

    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)
    always_normal, always_attack = None, None

    rows = []
    for metric in metrics:
        for m in detector_counts:
            detector = DistanceDetector(
                metric=metric, n_detectors=m, random_state=random_state
            )
            detector.fit(splits["X_self_train"])
            val_scores = detector.score_samples(splits["X_val"])
            test_scores = detector.score_samples(splits["X_test"])

            # F1-based baseline radius: selected on validation data, ratio-independent.
            baseline_radius, _ = select_threshold(val_scores, y_val)

            for ratio in ratios:
                c_fn = ratio * c_fp
                radius, _ = select_cost_threshold(val_scores, y_val, c_fp, c_fn)
                validation_cost = evaluate_cost(
                    y_val, labels_from_scores(val_scores, radius), c_fp, c_fn
                )["total_cost"]

                test_pred = labels_from_scores(test_scores, radius)
                cost = evaluate_cost(y_test, test_pred, c_fp, c_fn)
                baseline_cost = evaluate_cost(
                    y_test,
                    labels_from_scores(test_scores, baseline_radius),
                    c_fp,
                    c_fn,
                )["total_cost"]
                savings, savings_pct = compute_savings(baseline_cost, cost["total_cost"])

                always_normal, always_attack = trivial_strategy_costs(
                    y_test, c_fp, c_fn
                )
                fpr, alert_rate = rate_metrics(
                    cost["tn"], cost["fp"], cost["fn"], cost["tp"]
                )

                rows.append(
                    {
                        "metric": metric,
                        "n_detectors": int(m),
                        "c_fp": c_fp,
                        "c_fn": float(c_fn),
                        "cost_ratio": float(ratio),
                        "radius": radius,
                        "validation_cost": validation_cost,
                        "test_cost": cost["total_cost"],
                        "baseline_radius": float(baseline_radius),
                        "baseline_test_cost": baseline_cost,
                        "savings": savings,
                        "savings_pct": savings_pct,
                        "tn": cost["tn"],
                        "fp": cost["fp"],
                        "fn": cost["fn"],
                        "tp": cost["tp"],
                        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
                        "precision": float(
                            precision_score(y_test, test_pred, zero_division=0)
                        ),
                        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
                        "fpr": fpr,
                        "alert_rate": alert_rate,
                        "always_normal_cost": always_normal,
                        "always_attack_cost": always_attack,
                        "best_trivial_cost": min(always_normal, always_attack),
                    }
                )

    full = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    summary = select_best_configurations(full)
    return full, summary


def run_sensitivity_experiment(
    csv_path=DEFAULT_DATASET,
    output_full=DEFAULT_OUTPUT_FULL,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    cost_ratios=DEFAULT_RATIOS,
):
    """Load data, run the sensitivity grid, and write both CSV files."""
    splits = prepare_data(csv_path, random_state=random_state)
    full, summary = run_sensitivity_on_splits(
        splits,
        metrics=metrics,
        detector_counts=detector_counts,
        random_state=random_state,
        c_fp=c_fp,
        cost_ratios=cost_ratios,
    )
    for path, frame in ((output_full, full), (output_summary, summary)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return full, summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Cost-ratio sensitivity analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Path to the UNSW-NB15 CSV file.")
    parser.add_argument("--output-full", type=Path, default=DEFAULT_OUTPUT_FULL,
                        help="Path of the full results CSV.")
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY,
                        help="Path of the summary CSV.")
    parser.add_argument("--c-fp", type=float, default=DEFAULT_C_FP,
                        help="False-positive cost (fixed across ratios).")
    parser.add_argument("--ratios", type=str,
                        default=",".join(str(r) for r in DEFAULT_RATIOS),
                        help="Comma-separated c_fn/c_fp ratios.")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    ratios = cost_ratios_from_string(args.ratios)
    full, summary = run_sensitivity_experiment(
        args.dataset,
        args.output_full,
        args.output_summary,
        c_fp=args.c_fp,
        cost_ratios=ratios,
    )
    print(summary.to_string(index=False))
    print(f"\nWrote {len(full)} rows to {args.output_full}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
