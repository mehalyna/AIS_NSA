"""Break-even attack-prevalence analysis.

Net savings versus the detector-free always-normal benchmark:

    savings(p) = c_fn*p - expected_cost(p)

where expected_cost follows the prevalence model in ``prevalence_experiment``.
A positive savings value means the detector beats always-normal at prevalence p.

Selection (validation only): for each (metric, p, beta) the detector count m is
chosen by lowest validation expected cost (ties to smaller m), and its radius is
chosen by the capacity-constrained validation sweep. Test data is used only to
report descriptive test savings for the same configuration.

Sign-change intervals are reported between consecutive prevalence grid points
where the sign of savings flips (positive versus non-positive). They are reported
separately for validation (the selection objective) and test (descriptive only).

Theoretical bound: savings > 0 requires p > (c_detector*m/N)/(c_fn-c_tp), since
savings <= (c_fn-c_tp)*p - c_detector*m/N. The smallest m in the grid gives the
lowest bound.

Outputs:
- results/break_even_results.csv : every (metric, m, p, beta) row, with a
  ``selected`` flag for the validation-selected m, and the interval summaries.

Usage:
    python break_even_experiment.py [--dataset PATH] [--output PATH]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_experiment import DETECTOR_COUNTS, METRICS, RANDOM_STATE
from constrained_experiment import select_best_per_group
from data_preparation import prepare_data
from distance_detector import DistanceDetector
from prevalence_experiment import (
    DEFAULT_BETAS,
    DEFAULT_C_DETECTOR,
    DEFAULT_C_FN,
    DEFAULT_C_FP,
    DEFAULT_C_TP,
    HORIZON,
    class_rates,
    expected_costs,
    select_prevalence_threshold,
)

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "UNSW_NB15.csv"
DEFAULT_OUTPUT = HERE / "results" / "break_even_results.csv"
GRID_START = 0.0005
GRID_STOP = 0.02
GRID_STEP = 0.0001
_TOL = 1e-12

RESULT_COLUMNS = [
    "metric",
    "n_detectors",
    "beta",
    "prevalence",
    "selected",
    "c_fp",
    "c_fn",
    "c_tp",
    "c_detector",
    "horizon",
    "radius",
    "validation_expected_cost",
    "validation_normal_cost",
    "validation_savings",
    "test_expected_cost",
    "test_normal_cost",
    "test_savings",
    "test_fpr",
    "test_tpr",
    "test_expected_alert_rate",
    "capacity_violation",
    "theoretical_lower_bound",
    "validation_sign_change_intervals",
    "test_sign_change_intervals",
    "validation_m_at_crossing",
]


def break_even_prevalence_grid(start=GRID_START, stop=GRID_STOP, step=GRID_STEP):
    """Inclusive prevalence grid, rounded to avoid floating-point drift."""
    n = int(round((stop - start) / step)) + 1
    grid = np.round(start + step * np.arange(n), 10)
    return grid[grid <= stop + _TOL]


def break_even_lower_bound(c_detector, min_m, horizon, c_fn, c_tp):
    """Lower bound on the prevalence at which a detector can beat always-normal.

    Savings > 0 requires p > (c_detector*m/horizon)/(c_fn-c_tp) for the detector
    count m used, so the smallest m gives the bound.
    """
    if c_fn <= c_tp:
        raise ValueError("c_fn must be greater than c_tp for a finite bound")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    return (c_detector * min_m / horizon) / (c_fn - c_tp)


def find_sign_changes(prevalences, savings):
    """Return the sign-change intervals of ``savings`` over ``prevalences``.

    The sign is positive (savings > 0) or non-positive. Each returned interval
    is ``(p_low, p_high)`` between consecutive grid points where the sign flips.
    """
    p = np.asarray(prevalences, dtype=float)
    s = np.asarray(savings, dtype=float)
    if p.shape != s.shape or p.ndim != 1:
        raise ValueError("prevalences and savings must be 1-D arrays of equal length")
    if p.size < 2:
        return []
    order = np.argsort(p, kind="mergesort")
    p = p[order]
    positive = (s[order] > _TOL)
    flips = np.nonzero(positive[1:] != positive[:-1])[0]
    return [(float(p[i]), float(p[i + 1])) for i in flips]


def _format_intervals(intervals):
    if not intervals:
        return "none"
    return ";".join(f"[{lo:.4f},{hi:.4f}]" for lo, hi in intervals)


def run_break_even_on_splits(
    splits,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    c_fp=DEFAULT_C_FP,
    c_fn=DEFAULT_C_FN,
    c_tp=DEFAULT_C_TP,
    c_detector=DEFAULT_C_DETECTOR,
    prevalences=None,
    betas=DEFAULT_BETAS,
    horizon=HORIZON,
):
    """Run the break-even grid. Returns (rows_df, interval_summary_df)."""
    if prevalences is None:
        prevalences = break_even_prevalence_grid()
    prevalences = [float(p) for p in prevalences]
    betas = [float(b) for b in betas]
    if not prevalences or not betas:
        raise ValueError("prevalences and betas must not be empty")
    bound = break_even_lower_bound(c_detector, min(detector_counts), horizon, c_fn, c_tp)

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

            for p in prevalences:
                normal_cost = expected_costs(
                    0.0, 0.0, p, c_fp, c_fn, c_tp, 0.0, 0, horizon
                )["expected_cost"]
                for beta in betas:
                    radius, _, v_fpr, v_tpr, _ = select_prevalence_threshold(
                        val_scores, y_val, p, c_fp, c_fn, c_tp, beta
                    )
                    v_parts = expected_costs(
                        v_fpr, v_tpr, p, c_fp, c_fn, c_tp, c_detector, m, horizon
                    )
                    t_fpr, t_tpr = class_rates(test_scores, y_test, radius)
                    t_parts = expected_costs(
                        t_fpr, t_tpr, p, c_fp, c_fn, c_tp, c_detector, m, horizon
                    )
                    rows.append(
                        {
                            "metric": metric,
                            "n_detectors": int(m),
                            "beta": beta,
                            "prevalence": p,
                            "c_fp": c_fp,
                            "c_fn": c_fn,
                            "c_tp": c_tp,
                            "c_detector": c_detector,
                            "horizon": horizon,
                            "radius": radius,
                            "validation_expected_cost": v_parts["expected_cost"],
                            "validation_normal_cost": normal_cost,
                            "validation_savings": normal_cost - v_parts["expected_cost"],
                            "test_expected_cost": t_parts["expected_cost"],
                            "test_normal_cost": normal_cost,
                            "test_savings": normal_cost - t_parts["expected_cost"],
                            "test_fpr": t_fpr,
                            "test_tpr": t_tpr,
                            "test_expected_alert_rate": t_parts["expected_alert_rate"],
                            "capacity_violation": int(
                                t_parts["expected_alert_rate"] > beta + _TOL
                            ),
                            "theoretical_lower_bound": bound,
                        }
                    )

    full = pd.DataFrame(rows)
    selected = select_best_per_group(
        full, ["metric", "prevalence", "beta"], cost_col="validation_expected_cost"
    )
    key = ["metric", "n_detectors", "prevalence", "beta"]
    chosen = set(map(tuple, selected[key].to_numpy().tolist()))
    full["selected"] = [
        tuple(k) in chosen for k in full[key].to_numpy().tolist()
    ]

    summaries = []
    for (metric, beta), group in selected.groupby(["metric", "beta"], sort=True):
        curve = group.sort_values("prevalence")
        ps = curve["prevalence"].to_numpy()
        v_iv = find_sign_changes(ps, curve["validation_savings"].to_numpy())
        t_iv = find_sign_changes(ps, curve["test_savings"].to_numpy())
        m_at = []
        for lo, hi in v_iv:
            m_lo = int(curve.loc[np.isclose(curve["prevalence"], lo), "n_detectors"].iloc[0])
            m_hi = int(curve.loc[np.isclose(curve["prevalence"], hi), "n_detectors"].iloc[0])
            m_at.append(f"{m_lo}->{m_hi}")
        summaries.append(
            {
                "metric": metric,
                "beta": beta,
                "validation_intervals": _format_intervals(v_iv),
                "test_intervals": _format_intervals(t_iv),
                "validation_m_at_crossing": ";".join(m_at) if m_at else "none",
                "theoretical_lower_bound": bound,
            }
        )
    summary = pd.DataFrame(summaries)

    for _, s in summary.iterrows():
        mask = (full["metric"] == s["metric"]) & (full["beta"] == s["beta"])
        full.loc[mask, "validation_sign_change_intervals"] = s["validation_intervals"]
        full.loc[mask, "test_sign_change_intervals"] = s["test_intervals"]
        full.loc[mask, "validation_m_at_crossing"] = s["validation_m_at_crossing"]

    return full[RESULT_COLUMNS], summary


def run_break_even_experiment(
    csv_path=DEFAULT_DATASET,
    output=DEFAULT_OUTPUT,
    metrics=METRICS,
    detector_counts=DETECTOR_COUNTS,
    random_state=RANDOM_STATE,
    prevalences=None,
    betas=DEFAULT_BETAS,
):
    """Load data, run the break-even grid, write the results CSV."""
    splits = prepare_data(csv_path, random_state=random_state)
    full, summary = run_break_even_on_splits(
        splits,
        metrics=metrics,
        detector_counts=detector_counts,
        random_state=random_state,
        prevalences=prevalences,
        betas=betas,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(output, index=False)
    return full, summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Break-even prevalence analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    full, summary = run_break_even_experiment(args.dataset, args.output)
    print(summary.to_string(index=False))
    print(f"\nWrote {len(full)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
