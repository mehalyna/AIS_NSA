"""Economic cost evaluation for binary intrusion detection.

Labels: 0 = normal, 1 = attack.
A false positive (normal flagged as attack) costs ``c_fp``.
A false negative (attack missed) costs ``c_fn``.
"""

import numbers

import numpy as np


def _validate_labels(name, values):
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got {arr.ndim}-D")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
            or np.issubdtype(arr.dtype, np.bool_)):
        raise ValueError(f"{name} must be numeric binary labels (0 or 1)")
    if not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must contain only binary labels 0 and 1")
    return arr.astype(int)


def _validate_cost(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def evaluate_cost(y_true, y_pred, c_fp, c_fn):
    """Compute the confusion matrix and misclassification cost.

    Parameters
    ----------
    y_true : array-like of int
        Ground-truth binary labels (0 = normal, 1 = attack).
    y_pred : array-like of int
        Predicted binary labels (0 = normal, 1 = attack).
    c_fp : float
        Non-negative, finite cost of one false positive.
    c_fn : float
        Non-negative, finite cost of one false negative.

    Returns
    -------
    dict
        Keys: ``tn``, ``fp``, ``fn``, ``tp`` (int counts), ``fp_cost``,
        ``fn_cost``, ``total_cost``, ``cost_per_sample`` (float).

    Raises
    ------
    ValueError
        If inputs are empty, of unequal length, not 1-D, contain non-binary
        labels, or if costs are not finite non-negative real numbers.
    """
    yt = _validate_labels("y_true", y_true)
    yp = _validate_labels("y_pred", y_pred)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"y_true and y_pred must have equal length "
            f"({yt.shape[0]} != {yp.shape[0]})"
        )
    c_fp = _validate_cost("c_fp", c_fp)
    c_fn = _validate_cost("c_fn", c_fn)

    n = yt.shape[0]
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))

    fp_cost = c_fp * fp
    fn_cost = c_fn * fn
    total_cost = fp_cost + fn_cost
    cost_per_sample = total_cost / n

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fp_cost": fp_cost,
        "fn_cost": fn_cost,
        "total_cost": total_cost,
        "cost_per_sample": cost_per_sample,
    }
