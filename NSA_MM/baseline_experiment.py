"""Reproducible baseline experiment for distance-based anomaly detection.

Pipeline per configuration (metric, number of detectors):
1. Fit DistanceDetector on normal training samples only (X_self_train).
2. Score validation and test samples once each.
3. Select the radius that maximizes validation F1, using the rule
   attack if score > radius.
4. Apply the selected radius to the test set and record metrics and costs.

Usage:
    python baseline_experiment.py [--dataset PATH] [--output PATH]
"""

import argparse
import time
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

from data_preparation import prepare_data
from distance_detector import DistanceDetector
from economic_cost import evaluate_cost

METRICS = ("euclidean", "mahalanobis")
DETECTOR_COUNTS = (50, 100, 200, 500)
RANDOM_STATE = 42
C_FP = 1.0
C_FN = 10.0

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT = HERE / "results" / "baseline_results.csv"

RESULT_COLUMNS = [
    "metric",
    "n_detectors",
    "radius",
    "validation_f1",
    "test_f1",
    "precision",
    "recall",
    "roc_auc",
    "average_precision",
    "tn",
    "fp",
    "fn",
    "tp",
    "total_cost",
    "cost_per_sample",
    "fit_time_s",
    "scoring_time_s",
]


def labels_from_scores(scores, radius):
    """Apply the decision rule: attack (1) if score > radius, else normal (0)."""
    return (np.asarray(scores, dtype=float) > radius).astype(int)


def select_threshold(scores, y_true):
    """Return (radius, F1) maximizing F1 on the given labelled scores.

    Candidate radii are 0 and every distinct score. Because the rule is
    ``score > radius``, a candidate equal to a score never splits tied scores.
    Ties in F1 resolve to the smallest radius.
    """
    s_in = np.asarray(scores, dtype=float)
    y = np.asarray(y_true).astype(int)
    if s_in.ndim != 1 or y.ndim != 1 or s_in.shape[0] != y.shape[0]:
        raise ValueError("scores and y_true must be 1-D arrays of equal length")
    if s_in.shape[0] == 0:
        raise ValueError("scores must not be empty")
    if not np.isfinite(s_in).all() or (s_in < 0).any():
        raise ValueError("scores must be finite and non-negative")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels 0 and 1")

    total_pos = int(y.sum())
    if total_pos == 0:
        raise ValueError("validation split contains no attack samples")

    order = np.argsort(s_in, kind="mergesort")
    s = s_in[order]
    cum_pos = np.concatenate([[0], np.cumsum(y[order])])

    candidates = np.unique(np.concatenate([[0.0], s]))
    n_le = np.searchsorted(s, candidates, side="right")  # samples with score <= r
    pred_pos = s.shape[0] - n_le
    tp = total_pos - cum_pos[n_le]
    fp = pred_pos - tp
    fn = total_pos - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)

    best = int(np.argmax(f1))  # first maximum = smallest radius
    return float(candidates[best]), float(f1[best])


def run_baseline_on_splits(
    splits,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=C_FP,
    c_fn=C_FN,
):
    """Run the grid on prepared splits (as returned by ``prepare_data``).

    Only ``X_self_train`` is used for fitting. Validation labels select the
    radius; test data is used only for the final evaluation.
    """
    y_test = np.asarray(splits["y_test"]).astype(int)
    rows = []
    for metric in metrics:
        for m in detector_counts:
            detector = DistanceDetector(
                metric=metric, n_detectors=m, random_state=random_state
            )

            t0 = time.perf_counter()
            detector.fit(splits["X_self_train"])
            fit_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            val_scores = detector.score_samples(splits["X_val"])
            test_scores = detector.score_samples(splits["X_test"])
            scoring_time = time.perf_counter() - t0

            radius, validation_f1 = select_threshold(val_scores, splits["y_val"])
            test_pred = labels_from_scores(test_scores, radius)

            cost = evaluate_cost(y_test, test_pred, c_fp, c_fn)
            rows.append(
                {
                    "metric": metric,
                    "n_detectors": int(m),
                    "radius": radius,
                    "validation_f1": validation_f1,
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
                    "total_cost": cost["total_cost"],
                    "cost_per_sample": cost["cost_per_sample"],
                    "fit_time_s": fit_time,
                    "scoring_time_s": scoring_time,
                }
            )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def run_baseline_experiment(
    csv_path=DEFAULT_DATASET,
    output_path=DEFAULT_OUTPUT,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
):
    """Load data, run the grid, and write results to ``output_path``."""
    splits = prepare_data(csv_path, random_state=random_state)
    df = run_baseline_on_splits(
        splits,
        metrics=metrics,
        detector_counts=detector_counts,
        random_state=random_state,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the baseline experiment.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the UNSW-NB15 CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path of the results CSV to write.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    df = run_baseline_experiment(args.dataset, args.output)
    print(df.to_string(index=False))
    print(f"\nWrote {len(df)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
