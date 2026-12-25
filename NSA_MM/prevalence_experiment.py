"""Attack-prevalence sensitivity analysis.

Class-conditional rates are estimated on each split and then re-weighted to a
target attack prevalence p, without resampling or synthetic data:

    FPR = fraction of normal samples with score > radius
    TPR = fraction of attack samples with score > radius

    expected_cost = c_fp*(1-p)*FPR + c_fn*p*(1-TPR) + c_tp*p*TPR + c_detector*m/N
    expected_alert_rate = (1-p)*FPR + p*TPR

Selection (validation only): for each (metric, m, p, beta) the radius minimizing
the expected classification cost under expected alert rate <= beta is found with
the shared sorted-score sweep. Then, for each (metric, p, beta), the detector
count m with the lowest validation expected cost is chosen (ties to smaller m).

Evaluation: the selected radius is applied to test data, and its test rates are
re-weighted with the same p. Detector-free benchmarks (always-normal,
always-attack) use exact rates (0/0 and 1/1). A benchmark is feasible when its
expected alert rate is within beta.

Outputs:
- results/prevalence_results.csv : every (metric, m, p, beta) row.
- results/prevalence_summary.csv : validation-selected m per (metric, p, beta).

Usage:
    python prevalence_experiment.py [--dataset PATH] [--output-full PATH]
                                    [--output-summary PATH] [--prevalences LIST]
                                    [--betas LIST]
"""

import argparse
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import DETECTOR_COUNTS, METRICS, RANDOM_STATE, labels_from_scores
from constrained_experiment import build_sweep, capacity_metrics, select_best_per_group
from data_preparation import prepare_data
from distance_detector import DistanceDetector

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_FULL = HERE / "results" / "prevalence_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "prevalence_summary.csv"
HORIZON = 16467
DEFAULT_C_FP = 1.0
DEFAULT_C_FN = 10.0
DEFAULT_C_TP = 1.0
DEFAULT_C_DETECTOR = 5.0
DEFAULT_PREVALENCES = (0.001, 0.01, 0.05, 0.1, 0.25, 0.55)
DEFAULT_BETAS = (0.1, 0.4, 1.0)
_TOL = 1e-12

RESULT_COLUMNS = [
    "metric",
    "n_detectors",
    "prevalence",
    "c_fp",
    "c_fn",
    "c_tp",
    "c_detector",
    "horizon",
    "beta",
    "radius",
    "validation_fpr",
    "validation_tpr",
    "validation_expected_alert_rate",
    "validation_expected_cost",
    "test_fpr",
    "test_tpr",
    "expected_fp_cost",
    "expected_fn_cost",
    "expected_tp_cost",
    "expected_operating_cost",
    "expected_cost",
    "expected_alert_rate",
    "capacity_violation",
    "excess_alert_rate",
    "always_normal_cost",
    "always_attack_cost",
    "best_trivial_cost",
    "savings",
    "savings_pct",
]


def _check_nonneg(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _check_open_unit(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be finite and strictly between 0 and 1")
    return value


def _check_closed_unit(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return value


def expected_costs(fpr, tpr, p, c_fp, c_fn, c_tp, c_detector, n_detectors, horizon=HORIZON):
    """Prevalence-weighted cost components and expected alert rate.

    Returns a dict with weighted FP, FN and TP terms, the operating term
    c_detector*m/horizon, the total expected cost, and the expected alert rate.
    """
    fp_term = c_fp * (1.0 - p) * fpr
    fn_term = c_fn * p * (1.0 - tpr)
    tp_term = c_tp * p * tpr
    operating = c_detector * n_detectors / horizon
    return {
        "expected_fp_cost": fp_term,
        "expected_fn_cost": fn_term,
        "expected_tp_cost": tp_term,
        "expected_operating_cost": operating,
        "expected_cost": fp_term + fn_term + tp_term + operating,
        "expected_alert_rate": (1.0 - p) * fpr + p * tpr,
    }


def class_rates(scores, y_true, radius):
    """Return (FPR, TPR) at ``radius`` from class-conditional counts."""
    y = np.asarray(y_true).astype(int)
    pred = labels_from_scores(scores, radius)
    n_neg = int(np.sum(y == 0))
    n_pos = int(np.sum(y == 1))
    if n_neg == 0 or n_pos == 0:
        raise ValueError("both classes are required to estimate class-conditional rates")
    fpr = float(np.sum((y == 0) & (pred == 1)) / n_neg)
    tpr = float(np.sum((y == 1) & (pred == 1)) / n_pos)
    return fpr, tpr


def select_prevalence_threshold(scores, y_true, p, c_fp, c_fn, c_tp, beta):
    """Minimize expected validation cost under expected alert rate <= beta.

    Rates come from the validation split only and are re-weighted to prevalence p.
    Returns (radius, expected validation cost (classification only), FPR, TPR,
    expected alert rate). Ties resolve to the smallest feasible radius.
    """
    sweep = build_sweep(scores, y_true)
    candidates, fp, fn, alerts, n = sweep
    y = np.asarray(y_true).astype(int)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("validation split must contain both classes")
    tp = alerts - fp
    fpr = fp / n_neg
    tpr = tp / n_pos
    cost = c_fp * (1.0 - p) * fpr + c_fn * p * (1.0 - tpr) + c_tp * p * tpr
    alert = (1.0 - p) * fpr + p * tpr
    feasible = alert <= beta + _TOL
    masked = np.where(feasible, cost, np.inf)
    best = int(np.argmin(masked))
    return (
        float(candidates[best]),
        float(cost[best]),
        float(fpr[best]),
        float(tpr[best]),
        float(alert[best]),
    )


def _trivial_benchmarks(p, c_fp, c_fn, c_tp, beta):
    """Detector-free benchmarks with exact rates.

    always-normal: FPR=0, TPR=0 -> cost c_fn*p, alert 0 (always feasible).
    always-attack: FPR=1, TPR=1 -> cost c_fp*(1-p)+c_tp*p, alert 1 (feasible iff beta=1).
    Returns (normal_cost, attack_cost or NaN, best feasible cost).
    """
    normal = expected_costs(0.0, 0.0, p, c_fp, c_fn, c_tp, 0.0, 0)["expected_cost"]
    attack_alert = 1.0
    if attack_alert <= beta + _TOL:
        attack = expected_costs(1.0, 1.0, p, c_fp, c_fn, c_tp, 0.0, 0)["expected_cost"]
    else:
        attack = float("nan")
    best = min(v for v in (normal, attack) if not math.isnan(v))
    return normal, attack, best


def run_prevalence_on_splits(
    splits,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    c_fn=DEFAULT_C_FN,
    c_tp=DEFAULT_C_TP,
    c_detector=DEFAULT_C_DETECTOR,
    prevalences=DEFAULT_PREVALENCES,
    betas=DEFAULT_BETAS,
    horizon=HORIZON,
):
    """Run the prevalence grid. Returns (full_df, summary_df)."""
    c_fp = _check_nonneg("c_fp", c_fp)
    c_fn = _check_nonneg("c_fn", c_fn)
    c_tp = _check_nonneg("c_tp", c_tp)
    c_detector = _check_nonneg("c_detector", c_detector)
    ps = [_check_open_unit("prevalence", p) for p in prevalences]
    bs = [_check_closed_unit("beta", b) for b in betas]
    if not ps or not bs:
        raise ValueError("prevalences and betas must not be empty")

    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)

    rows = []
    for metric in metrics:
        for m in detector_counts:
            detector = DistanceDetector(
                metric=metric, n_detectors=m, random_state=random_state
            )
            detector.fit(splits["X_self_train"])
            val_scores = detector.score_samples(splits["X_val"])
            test_scores = detector.score_samples(splits["X_test"])

            for p in ps:
                for beta in bs:
                    radius, val_cost, v_fpr, v_tpr, v_alert = select_prevalence_threshold(
                        val_scores, y_val, p, c_fp, c_fn, c_tp, beta
                    )
                    t_fpr, t_tpr = class_rates(test_scores, y_test, radius)
                    parts = expected_costs(
                        t_fpr, t_tpr, p, c_fp, c_fn, c_tp, c_detector, m, horizon
                    )
                    violation, excess = capacity_metrics(parts["expected_alert_rate"], beta)
                    normal, attack, best = _trivial_benchmarks(p, c_fp, c_fn, c_tp, beta)
                    if math.isnan(best):
                        raise RuntimeError("no feasible trivial benchmark")
                    savings = best - parts["expected_cost"]
                    savings_pct = 100.0 * savings / best if best > 0 else float("nan")

                    # Validation expected total includes the operating term, which
                    # does not depend on the radius, so it only affects choice of m.
                    v_total = val_cost + c_detector * m / horizon

                    rows.append(
                        {
                            "metric": metric,
                            "n_detectors": int(m),
                            "prevalence": p,
                            "c_fp": c_fp,
                            "c_fn": c_fn,
                            "c_tp": c_tp,
                            "c_detector": c_detector,
                            "horizon": horizon,
                            "beta": beta,
                            "radius": radius,
                            "validation_fpr": v_fpr,
                            "validation_tpr": v_tpr,
                            "validation_expected_alert_rate": v_alert,
                            "validation_expected_cost": v_total,
                            "test_fpr": t_fpr,
                            "test_tpr": t_tpr,
                            "expected_fp_cost": parts["expected_fp_cost"],
                            "expected_fn_cost": parts["expected_fn_cost"],
                            "expected_tp_cost": parts["expected_tp_cost"],
                            "expected_operating_cost": parts["expected_operating_cost"],
                            "expected_cost": parts["expected_cost"],
                            "expected_alert_rate": parts["expected_alert_rate"],
                            "capacity_violation": violation,
                            "excess_alert_rate": excess,
                            "always_normal_cost": normal,
                            "always_attack_cost": attack,
                            "best_trivial_cost": best,
                            "savings": savings,
                            "savings_pct": savings_pct,
                        }
                    )

    full = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    summary = select_best_per_group(
        full, ["metric", "prevalence", "beta"], cost_col="validation_expected_cost"
    )
    return full, summary


def run_prevalence_experiment(
    csv_path=DEFAULT_DATASET,
    output_full=DEFAULT_OUTPUT_FULL,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    prevalences=DEFAULT_PREVALENCES,
    betas=DEFAULT_BETAS,
):
    """Load data, run the prevalence grid, and write both CSV files."""
    splits = prepare_data(csv_path, random_state=random_state)
    full, summary = run_prevalence_on_splits(
        splits,
        metrics=metrics,
        detector_counts=detector_counts,
        random_state=random_state,
        prevalences=prevalences,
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
    parser = argparse.ArgumentParser(description="Attack-prevalence sensitivity analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-full", type=Path, default=DEFAULT_OUTPUT_FULL)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    parser.add_argument("--prevalences", type=str,
                        default=",".join(str(v) for v in DEFAULT_PREVALENCES))
    parser.add_argument("--betas", type=str,
                        default=",".join(str(v) for v in DEFAULT_BETAS))
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    full, summary = run_prevalence_experiment(
        args.dataset,
        args.output_full,
        args.output_summary,
        prevalences=_parse_floats(args.prevalences),
        betas=_parse_floats(args.betas),
    )
    print(summary.to_string(index=False))
    print(f"\nWrote {len(full)} rows to {args.output_full}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
