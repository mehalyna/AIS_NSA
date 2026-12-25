"""Extended economic optimization under alert-capacity constraints.

Objective (validation only):
    normalized_total = (FP*c_fp + FN*c_fn + TP*c_tp) / n_split
                       + c_detector * n_detectors / HORIZON

The classification part is normalized per sample of the split being scored.
The operating part is normalized by the fixed reference horizon HORIZON, the
same for validation and test, so both objectives use one common scale.

For each (metric, m, c_tp, beta) the radius minimizing classification cost
under alert capacity (FP+TP)/N <= beta is found with the shared sorted-score
sweep. The operating term does not depend on the radius, so it only affects
the choice of m. For each (metric, c_tp, c_detector, beta) the m with the lowest
validation objective is selected (ties to smaller m). The selected radius is
applied to test data without retuning.

Detector-free benchmarks (always-normal, always-attack) are costed under the
same classification costs. A benchmark is feasible only if its validation alert
rate is within beta.

Outputs:
- results/extended_results.csv : every (metric, m, c_tp, c_detector, beta) row.
- results/extended_summary.csv : validation-selected m per (metric, c_tp, c_detector, beta).

Usage:
    python extended_experiment.py [--dataset PATH] [--output-full PATH]
                                  [--output-summary PATH] [--c-fp COST] [--c-fn COST]
                                  [--c-tp LIST] [--c-detector LIST] [--betas LIST]
"""

import argparse
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import DETECTOR_COUNTS, METRICS, RANDOM_STATE, labels_from_scores
from constrained_experiment import (
    build_sweep,
    capacity_metrics,
    select_best_per_group,
)
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from extended_cost import evaluate_extended_cost

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_FULL = HERE / "results" / "extended_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "extended_summary.csv"
HORIZON = 16467
DEFAULT_C_FP = 1.0
DEFAULT_C_FN = 10.0
DEFAULT_C_TP = (0.0, 1.0, 3.0, 5.0)
DEFAULT_C_DETECTOR = (0.0, 1.0, 5.0, 10.0)
DEFAULT_BETAS = (0.4, 0.6, 1.0)
_TOL = 1e-12

RESULT_COLUMNS = [
    "metric",
    "n_detectors",
    "c_fp",
    "c_fn",
    "c_tp",
    "c_detector",
    "beta",
    "radius",
    "validation_alert_rate",
    "validation_classification_per_sample",
    "validation_operating_normalized",
    "validation_normalized_total",
    "tn",
    "fp",
    "fn",
    "tp",
    "fp_cost",
    "fn_cost",
    "tp_cost",
    "operating_cost",
    "classification_per_sample",
    "operating_normalized",
    "normalized_total_cost",
    "fpr",
    "recall",
    "precision",
    "test_alert_rate",
    "capacity_violation",
    "excess_alert_rate",
    "always_normal_test_cost",
    "always_attack_test_cost",
    "best_benchmark_test_cost",
]


def _check_nonneg(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _check_beta(beta):
    if isinstance(beta, (bool, np.bool_)) or not isinstance(beta, numbers.Real):
        raise ValueError("beta must be a real number")
    beta = float(beta)
    if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be finite and within [0, 1]")
    return beta


def normalized_objective(fp_cost, fn_cost, tp_cost, n_split, n_detectors, c_detector,
                         horizon=HORIZON):
    """Return (classification per sample, raw operating cost, normalized operating,
    normalized total) for one configuration on a split of ``n_split`` samples."""
    if n_split <= 0:
        raise ValueError("n_split must be positive")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    classification = (fp_cost + fn_cost + tp_cost) / n_split
    operating_raw = c_detector * n_detectors
    operating_norm = operating_raw / horizon
    return classification, operating_raw, operating_norm, classification + operating_norm


def select_extended_threshold(sweep, c_fp, c_fn, c_tp, beta):
    """Minimize classification cost under the alert cap (FP+TP)/N <= beta.

    Uses the sorted-score sweep from ``constrained_experiment.build_sweep``.
    Returns (radius, raw classification cost, validation alert rate).
    Ties in cost resolve to the smallest feasible radius.
    """
    candidates, fp, fn, alerts, n = sweep
    tp = alerts - fp
    cost = c_fp * fp + c_fn * fn + c_tp * tp
    feasible = alerts <= beta * n + _TOL
    masked = np.where(feasible, cost, np.inf)
    best = int(np.argmin(masked))
    return float(candidates[best]), float(cost[best]), float(alerts[best] / n)


def select_detector_count(rows_df):
    """Choose m by lowest validation normalized total; ties to smaller m."""
    return select_best_per_group(
        rows_df, ["metric", "c_tp", "c_detector", "beta"],
        cost_col="validation_normalized_total",
    )


def _benchmarks(y_val, y_test, c_fp, c_fn, c_tp, beta):
    """Detector-free benchmarks: always-normal and always-attack test costs.

    Feasibility is judged on validation alert rate. Infeasible benchmarks are NaN.
    """
    n_val, n_test = len(y_val), len(y_test)
    out = {}
    for name, value in (("normal", 0), ("attack", 1)):
        pred_val = np.full(n_val, value, dtype=int)
        alert_val = pred_val.sum() / n_val
        if alert_val > beta + _TOL:
            out[name] = float("nan")
            continue
        pred_test = np.full(n_test, value, dtype=int)
        cost = evaluate_extended_cost(y_test, pred_test, c_fp, c_fn, c_tp)
        out[name] = cost["total_cost"] / n_test
    best = min((v for v in out.values() if not math.isnan(v)), default=float("nan"))
    return out["normal"], out["attack"], best


def run_extended_on_splits(
    splits,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    c_fn=DEFAULT_C_FN,
    c_tps=DEFAULT_C_TP,
    c_detectors=DEFAULT_C_DETECTOR,
    betas=DEFAULT_BETAS,
    horizon=HORIZON,
):
    """Run the extended grid. Returns (full_df, summary_df)."""
    c_fp = _check_nonneg("c_fp", c_fp)
    c_fn = _check_nonneg("c_fn", c_fn)
    c_tps = [_check_nonneg("c_tp", v) for v in c_tps]
    c_detectors = [_check_nonneg("c_detector", v) for v in c_detectors]
    betas = [_check_beta(b) for b in betas]
    if not (c_tps and c_detectors and betas):
        raise ValueError("c_tp, c_detector and beta lists must not be empty")

    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)
    n_val, n_test = len(y_val), len(y_test)

    rows = []
    for metric in metrics:
        for m in detector_counts:
            detector = DistanceDetector(
                metric=metric, n_detectors=m, random_state=random_state
            )
            detector.fit(splits["X_self_train"])
            val_scores = detector.score_samples(splits["X_val"])
            test_scores = detector.score_samples(splits["X_test"])
            sweep = build_sweep(val_scores, y_val)

            for c_tp in c_tps:
                for beta in betas:
                    radius, _, val_alert = select_extended_threshold(
                        sweep, c_fp, c_fn, c_tp, beta
                    )
                    val_pred = labels_from_scores(val_scores, radius)
                    test_pred = labels_from_scores(test_scores, radius)
                    test_alert = float(test_pred.sum()) / n_test
                    violation, excess = capacity_metrics(test_alert, beta)

                    for c_detector in c_detectors:
                        vc = evaluate_extended_cost(
                            y_val, val_pred, c_fp, c_fn, c_tp, m, c_detector
                        )
                        tc = evaluate_extended_cost(
                            y_test, test_pred, c_fp, c_fn, c_tp, m, c_detector
                        )
                        v_cls, _, _, v_total = normalized_objective(
                            vc["fp_cost"], vc["fn_cost"], vc["tp_cost"],
                            n_val, m, c_detector, horizon,
                        )
                        t_cls, _, t_op_norm, t_total = normalized_objective(
                            tc["fp_cost"], tc["fn_cost"], tc["tp_cost"],
                            n_test, m, c_detector, horizon,
                        )
                        tn, fp, fn, tp = tc["tn"], tc["fp"], tc["fn"], tc["tp"]
                        negatives = tn + fp
                        positives_pred = tp + fp
                        positives_true = tp + fn
                        rows.append(
                            {
                                "metric": metric,
                                "n_detectors": int(m),
                                "c_fp": c_fp,
                                "c_fn": c_fn,
                                "c_tp": c_tp,
                                "c_detector": c_detector,
                                "beta": beta,
                                "radius": radius,
                                "validation_alert_rate": val_alert,
                                "validation_classification_per_sample": v_cls,
                                "validation_operating_normalized": (
                                    c_detector * m / horizon
                                ),
                                "validation_normalized_total": v_total,
                                "tn": tn,
                                "fp": fp,
                                "fn": fn,
                                "tp": tp,
                                "fp_cost": tc["fp_cost"],
                                "fn_cost": tc["fn_cost"],
                                "tp_cost": tc["tp_cost"],
                                "operating_cost": tc["operating_cost"],
                                "classification_per_sample": t_cls,
                                "operating_normalized": t_op_norm,
                                "normalized_total_cost": t_total,
                                "fpr": fp / negatives if negatives > 0 else 0.0,
                                "recall": tp / positives_true if positives_true > 0 else 0.0,
                                "precision": tp / positives_pred if positives_pred > 0 else 0.0,
                                "test_alert_rate": test_alert,
                                "capacity_violation": violation,
                                "excess_alert_rate": excess,
                            }
                        )

    full = pd.DataFrame(rows)

    # Benchmarks depend only on (c_tp, beta): compute once and attach.
    bench_rows = []
    for c_tp in c_tps:
        for beta in betas:
            normal, attack, best = _benchmarks(y_val, y_test, c_fp, c_fn, c_tp, beta)
            bench_rows.append(
                {
                    "c_tp": c_tp,
                    "beta": beta,
                    "always_normal_test_cost": normal,
                    "always_attack_test_cost": attack,
                    "best_benchmark_test_cost": best,
                }
            )
    full = full.merge(pd.DataFrame(bench_rows), on=["c_tp", "beta"], how="left",
                      validate="many_to_one")
    full = full[RESULT_COLUMNS]

    summary = select_detector_count(full)
    return full, summary


def run_extended_experiment(
    csv_path=DEFAULT_DATASET,
    output_full=DEFAULT_OUTPUT_FULL,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    c_fn=DEFAULT_C_FN,
    c_tps=DEFAULT_C_TP,
    c_detectors=DEFAULT_C_DETECTOR,
    betas=DEFAULT_BETAS,
):
    """Load data, run the extended grid, and write both CSV files."""
    splits = prepare_data(csv_path, random_state=random_state)
    full, summary = run_extended_on_splits(
        splits,
        metrics=metrics,
        detector_counts=detector_counts,
        random_state=random_state,
        c_fp=c_fp,
        c_fn=c_fn,
        c_tps=c_tps,
        c_detectors=c_detectors,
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
    parser = argparse.ArgumentParser(description="Extended economic optimization.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-full", type=Path, default=DEFAULT_OUTPUT_FULL)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    parser.add_argument("--c-fp", type=float, default=DEFAULT_C_FP)
    parser.add_argument("--c-fn", type=float, default=DEFAULT_C_FN)
    parser.add_argument("--c-tp", type=str,
                        default=",".join(str(v) for v in DEFAULT_C_TP))
    parser.add_argument("--c-detector", type=str,
                        default=",".join(str(v) for v in DEFAULT_C_DETECTOR))
    parser.add_argument("--betas", type=str,
                        default=",".join(str(v) for v in DEFAULT_BETAS))
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    full, summary = run_extended_experiment(
        args.dataset,
        args.output_full,
        args.output_summary,
        c_fp=args.c_fp,
        c_fn=args.c_fn,
        c_tps=_parse_floats(args.c_tp),
        c_detectors=_parse_floats(args.c_detector),
        betas=_parse_floats(args.betas),
    )
    print(summary.to_string(index=False))
    print(f"\nWrote {len(full)} rows to {args.output_full}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
