"""Extended economic cost model.

Extends the basic FP/FN cost model with:
- a response cost per true positive (``c_tp``), and
- an operating cost per deployed detector (``c_detector``), charged once over
  the same evaluation horizon as the classification costs.

Each sample contributes exactly one confusion-matrix cell, so response costs
are counted once per TP. The operating cost is a single term for the whole
evaluation, not per sample.
"""

import math
import numbers

import numpy as np

from economic_cost import evaluate_cost


def _check_nonneg_cost(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _check_detector_count(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError("n_detectors must be a non-negative integer")
    if value < 0:
        raise ValueError("n_detectors must be a non-negative integer")
    return int(value)


def evaluate_extended_cost(
    y_true, y_pred, c_fp, c_fn, c_tp=0.0, n_detectors=0, c_detector=0.0
):
    """Compute classification plus response and operating costs.

    Parameters
    ----------
    y_true, y_pred : array-like of int
        Binary labels (0 = normal, 1 = attack).
    c_fp, c_fn : float
        Non-negative, finite costs of one false positive / false negative.
    c_tp : float, default 0
        Non-negative, finite response cost of one true positive.
    n_detectors : int, default 0
        Number of deployed detectors (non-negative integer).
    c_detector : float, default 0
        Non-negative, finite operating cost per detector over the evaluation.

    Returns
    -------
    dict
        Keys: ``tn``, ``fp``, ``fn``, ``tp`` (counts), ``fp_cost``, ``fn_cost``,
        ``tp_cost``, ``operating_cost``, ``total_cost``, ``cost_per_sample``.

    Raises
    ------
    ValueError
        For invalid labels or inputs (see ``evaluate_cost``), or for negative,
        non-finite or non-numeric ``c_tp``, ``c_detector``, or a bad
        ``n_detectors``.
    """
    c_tp = _check_nonneg_cost("c_tp", c_tp)
    c_detector = _check_nonneg_cost("c_detector", c_detector)
    n_detectors = _check_detector_count(n_detectors)

    base = evaluate_cost(y_true, y_pred, c_fp, c_fn)
    n = base["tn"] + base["fp"] + base["fn"] + base["tp"]

    tp_cost = c_tp * base["tp"]
    operating_cost = c_detector * n_detectors
    total_cost = base["fp_cost"] + base["fn_cost"] + tp_cost + operating_cost

    return {
        "tn": base["tn"],
        "fp": base["fp"],
        "fn": base["fn"],
        "tp": base["tp"],
        "fp_cost": base["fp_cost"],
        "fn_cost": base["fn_cost"],
        "tp_cost": tp_cost,
        "operating_cost": operating_cost,
        "total_cost": total_cost,
        "cost_per_sample": total_cost / n,
    }
