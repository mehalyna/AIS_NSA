"""Budget-constrained optimization and scenario ROSI.

All quantities are absolute totals over a fixed horizon N (16467), for an
attack prevalence p. For a configuration with class-conditional rates FPR and TPR:

    baseline_loss = N*p*c_fn                          (always-normal loss)
    residual_loss = N*p*(1-TPR)*c_fn
    security_cost = N*((1-p)*FPR*c_fp + p*TPR*c_tp) + c_detector*m
    total_cost    = residual_loss + security_cost
    net_benefit   = baseline_loss - total_cost
    ROSI          = 100*net_benefit/security_cost     (undefined if security_cost = 0)

Decision rule (validation only): among detector configurations (m, radius) and
the detector-free always-normal decision, choose the one with the lowest
validation total cost that satisfies security_cost <= B and expected alert rate
<= beta. Always-normal has zero security cost and is always eligible. Ties are
broken toward fewer detectors, so always-normal wins ties.

The selected decision is then applied to test data without retuning. Budget and
capacity violations on test are recorded, not corrected.

Outputs:
- results/budget_results.csv : every candidate decision with its costs.
- results/budget_summary.csv : selected decision per (metric, p, budget).

Usage:
    python budget_experiment.py [--dataset PATH] [--output-full PATH]
                                [--output-summary PATH]
"""

import argparse
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import DETECTOR_COUNTS, METRICS, RANDOM_STATE
from constrained_experiment import build_sweep, select_best_per_group
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from prevalence_experiment import class_rates, labels_from_scores

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT_FULL = HERE / "results" / "budget_results.csv"
DEFAULT_OUTPUT_SUMMARY = HERE / "results" / "budget_summary.csv"
HORIZON = 16467
DEFAULT_C_FP = 1.0
DEFAULT_C_FN = 10.0
DEFAULT_C_TP = 1.0
DEFAULT_C_DETECTOR = 5.0
DEFAULT_PREVALENCES = (0.01, 0.05, 0.1)
DEFAULT_BUDGETS = (250.0, 500.0, 1000.0, 2000.0, 4000.0)
DEFAULT_BETA = 0.1
_TOL = 1e-9

RESULT_COLUMNS = [
    "row_id",
    "metric",
    "decision",
    "n_detectors",
    "prevalence",
    "budget",
    "beta",
    "horizon",
    "c_fp",
    "c_fn",
    "c_tp",
    "c_detector",
    "feasible",
    "radius",
    "validation_fpr",
    "validation_tpr",
    "validation_security_cost",
    "validation_total_cost",
    "test_fpr",
    "test_tpr",
    "test_alert_rate",
    "baseline_loss",
    "residual_loss",
    "security_cost",
    "total_cost",
    "net_benefit",
    "rosi",
    "budget_violation",
    "excess_security_cost",
    "capacity_violation",
    "selected",
]


def _check_nonneg(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _check_unit(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return value


def budget_terms(fpr, tpr, p, m, c_fp, c_fn, c_tp, c_detector, horizon=HORIZON):
    """Return the absolute loss, security and ROSI terms for one decision."""
    baseline = horizon * p * c_fn
    residual = horizon * p * (1.0 - tpr) * c_fn
    security = horizon * ((1.0 - p) * fpr * c_fp + p * tpr * c_tp) + c_detector * m
    total = residual + security
    net = baseline - total
    rosi = 100.0 * net / security if security > 0 else float("nan")
    return {
        "baseline_loss": baseline,
        "residual_loss": residual,
        "security_cost": security,
        "total_cost": total,
        "net_benefit": net,
        "rosi": rosi,
        "alert_rate": (1.0 - p) * fpr + p * tpr,
    }


def select_budget_radius(sweep, n_neg, n_pos, p, m, budget, beta,
                         c_fp, c_fn, c_tp, c_detector, horizon=HORIZON):
    """Minimize validation total cost under security <= budget and alert <= beta.

    Returns (radius, fpr, tpr, total_cost) or None when no radius is feasible.
    Ties in total cost resolve to the smallest radius.
    """
    candidates, fp, fn, alerts, _ = sweep
    tp = alerts - fp
    fpr = fp / n_neg
    tpr = tp / n_pos
    security = horizon * ((1.0 - p) * fpr * c_fp + p * tpr * c_tp) + c_detector * m
    residual = horizon * p * (1.0 - tpr) * c_fn
    total = residual + security
    alert = (1.0 - p) * fpr + p * tpr
    feasible = (security <= budget + _TOL) & (alert <= beta + _TOL)
    if not feasible.any():
        return None
    masked = np.where(feasible, total, np.inf)
    best = int(np.argmin(masked))
    return float(candidates[best]), float(fpr[best]), float(tpr[best]), float(total[best])


def _row(metric, decision, m, p, budget, beta, costs, horizon):
    base = {
        "metric": metric,
        "decision": decision,
        "n_detectors": int(m),
        "prevalence": p,
        "budget": budget,
        "beta": beta,
        "horizon": horizon,
        "c_fp": costs["c_fp"],
        "c_fn": costs["c_fn"],
        "c_tp": costs["c_tp"],
        "c_detector": costs["c_detector"],
    }
    return base


def run_budget_on_splits(
    splits,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    c_fn=DEFAULT_C_FN,
    c_tp=DEFAULT_C_TP,
    c_detector=DEFAULT_C_DETECTOR,
    prevalences=DEFAULT_PREVALENCES,
    budgets=DEFAULT_BUDGETS,
    beta=DEFAULT_BETA,
    horizon=HORIZON,
):
    """Run the budget grid. Returns (full_df, summary_df)."""
    c_fp = _check_nonneg("c_fp", c_fp)
    c_fn = _check_nonneg("c_fn", c_fn)
    c_tp = _check_nonneg("c_tp", c_tp)
    c_detector = _check_nonneg("c_detector", c_detector)
    beta = _check_unit("beta", beta)
    ps = [_check_unit("prevalence", p) for p in prevalences]
    bs = [_check_nonneg("budget", b) for b in budgets]
    if not ps or not bs:
        raise ValueError("prevalences and budgets must not be empty")
    costs = {"c_fp": c_fp, "c_fn": c_fn, "c_tp": c_tp, "c_detector": c_detector}

    y_val = np.asarray(splits["y_val"]).astype(int)
    y_test = np.asarray(splits["y_test"]).astype(int)
    n_pos_v = int(np.sum(y_val == 1))
    n_neg_v = int(np.sum(y_val == 0))
    if n_pos_v == 0 or n_neg_v == 0:
        raise ValueError("validation split must contain both classes")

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

            for p in ps:
                for budget in bs:
                    chosen = select_budget_radius(
                        sweep, n_neg_v, n_pos_v, p, m, budget, beta,
                        c_fp, c_fn, c_tp, c_detector, horizon,
                    )
                    row = _row(metric, "detector", m, p, budget, beta, costs, horizon)
                    if chosen is None:
                        row.update({"feasible": 0, "radius": np.nan})
                        rows.append(row)
                        continue
                    radius, v_fpr, v_tpr, v_total = chosen
                    v_terms = budget_terms(v_fpr, v_tpr, p, m, c_fp, c_fn, c_tp,
                                           c_detector, horizon)
                    t_fpr, t_tpr = class_rates(test_scores, y_test, radius)
                    t_terms = budget_terms(t_fpr, t_tpr, p, m, c_fp, c_fn, c_tp,
                                           c_detector, horizon)
                    row.update(
                        {
                            "feasible": 1,
                            "radius": radius,
                            "validation_fpr": v_fpr,
                            "validation_tpr": v_tpr,
                            "validation_security_cost": v_terms["security_cost"],
                            "validation_total_cost": v_total,
                            "test_fpr": t_fpr,
                            "test_tpr": t_tpr,
                            "test_alert_rate": t_terms["alert_rate"],
                            "baseline_loss": t_terms["baseline_loss"],
                            "residual_loss": t_terms["residual_loss"],
                            "security_cost": t_terms["security_cost"],
                            "total_cost": t_terms["total_cost"],
                            "net_benefit": t_terms["net_benefit"],
                            "rosi": t_terms["rosi"],
                            "budget_violation": int(
                                t_terms["security_cost"] > budget + _TOL
                            ),
                            "excess_security_cost": max(
                                0.0, t_terms["security_cost"] - budget
                            ),
                            "capacity_violation": int(
                                t_terms["alert_rate"] > beta + _TOL
                            ),
                        }
                    )
                    rows.append(row)

    # Detector-free always-normal decision: zero security cost, always eligible.
    for metric in metrics:
        for p in ps:
            for budget in bs:
                terms = budget_terms(0.0, 0.0, p, 0, c_fp, c_fn, c_tp, c_detector, horizon)
                row = _row(metric, "always_normal", 0, p, budget, beta, costs, horizon)
                row.update(
                    {
                        "feasible": 1,
                        "radius": np.nan,
                        "validation_fpr": 0.0,
                        "validation_tpr": 0.0,
                        "validation_security_cost": 0.0,
                        "validation_total_cost": terms["total_cost"],
                        "test_fpr": 0.0,
                        "test_tpr": 0.0,
                        "test_alert_rate": 0.0,
                        "baseline_loss": terms["baseline_loss"],
                        "residual_loss": terms["residual_loss"],
                        "security_cost": 0.0,
                        "total_cost": terms["total_cost"],
                        "net_benefit": terms["net_benefit"],
                        "rosi": float("nan"),
                        "budget_violation": 0,
                        "excess_security_cost": 0.0,
                        "capacity_violation": 0,
                    }
                )
                rows.append(row)

    full = pd.DataFrame(rows)
    full.insert(0, "row_id", np.arange(len(full)))
    full["selected"] = 0

    eligible = full[full["feasible"] == 1]
    summary = select_best_per_group(
        eligible, ["metric", "prevalence", "budget"], cost_col="validation_total_cost"
    )
    full.loc[full["row_id"].isin(summary["row_id"]), "selected"] = 1
    full = full.reindex(columns=RESULT_COLUMNS)
    return full, summary.reindex(columns=RESULT_COLUMNS)


def run_budget_experiment(
    csv_path=DEFAULT_DATASET,
    output_full=DEFAULT_OUTPUT_FULL,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    prevalences=DEFAULT_PREVALENCES,
    budgets=DEFAULT_BUDGETS,
):
    """Load data, run the budget grid, and write both CSV files."""
    splits = prepare_data(csv_path, random_state=random_state)
    full, summary = run_budget_on_splits(
        splits,
        metrics=metrics,
        detector_counts=detector_counts,
        random_state=random_state,
        prevalences=prevalences,
        budgets=budgets,
    )
    for path, frame in ((output_full, full), (output_summary, summary)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return full, summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Budget-constrained ROSI analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-full", type=Path, default=DEFAULT_OUTPUT_FULL)
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    full, summary = run_budget_experiment(
        args.dataset, args.output_full, args.output_summary
    )
    print(summary.to_string(index=False))
    print(f"\nWrote {len(full)} rows to {args.output_full}")
    print(f"Wrote {len(summary)} rows to {args.output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
