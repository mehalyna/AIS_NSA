"""Hierarchical Mamdani fuzzy model for threat severity.

Structure:
    Stage 1: K = F1(A, V, I)   asset/vulnerability/impact severity
    Stage 2: q = F2(s, K)      threat severity from anomaly score and K

Membership functions (same three sets for every input and intermediate output, on [0, 1]):
    Low    : left shoulder, 1 at 0.0, falls to 0 at 0.5
    Medium : triangle (0.25, 0.5, 0.75)
    High   : right shoulder, rises from 0 at 0.5 to 1 at 1.0

Rules:
    Stage 1 (27 rules, one per combination of A, V, I levels): the consequent is
        Low if the level indices sum to <= 1, Medium if 2..4, High if >= 5.
        This is monotone: raising any input never lowers K.
    Stage 2 (9 rules, explicit table, monotone in s and K):
            K=Low   K=Medium  K=High
        s=Low    Low     Low      Medium
        s=Medium Low     Medium   High
        s=High   Medium  High     High

Inference: min for AND, clipped consequents, max aggregation, centroid defuzzification
on a 1001-point grid. If no rule fires, the stage output falls back to the neutral 0.5.

Limitations:
    - Only three linguistic levels per variable; output resolution is coarse.
    - Rule consequents and membership parameters are hand-chosen, not learned or validated
      against data; the model is an interpretable baseline, not a calibrated risk score.
    - Equal weighting of A, V and I; no per-input importance or rule weights.
    - Centroid is computed on a discrete grid, so results are approximate to about 1e-3.
    - The fallback for zero activation is a neutral value and can hide an unmodelled case.
"""

import itertools
import math
import numbers

import numpy as np

LEVELS = ("Low", "Medium", "High")
_LEVEL_INDEX = {"Low": 0, "Medium": 1, "High": 2}

# Piecewise-linear membership definitions: (breakpoints, membership values).
# np.interp clamps outside the breakpoints, which gives the shoulders.
_MF = {
    "Low": ([0.0, 0.5], [1.0, 0.0]),
    "Medium": ([0.25, 0.5, 0.75], [0.0, 1.0, 0.0]),
    "High": ([0.5, 1.0], [0.0, 1.0]),
}

_GRID = np.linspace(0.0, 1.0, 1001)
_GRID_MU = {label: np.interp(_GRID, *_MF[label]) for label in LEVELS}
_NEUTRAL = 0.5


def _level_from_index_sum(total):
    if total <= 1:
        return "Low"
    if total <= 4:
        return "Medium"
    return "High"


# Stage 1: (A, V, I) -> K
_STAGE1_RULES = [
    ((a, v, i), _level_from_index_sum(_LEVEL_INDEX[a] + _LEVEL_INDEX[v] + _LEVEL_INDEX[i]))
    for a, v, i in itertools.product(LEVELS, repeat=3)
]

# Stage 2: (s, K) -> q, explicit table
_STAGE2_TABLE = {
    "Low": {"Low": "Low", "Medium": "Low", "High": "Medium"},
    "Medium": {"Low": "Low", "Medium": "Medium", "High": "High"},
    "High": {"Low": "Medium", "Medium": "High", "High": "High"},
}
_STAGE2_RULES = [
    ((s, k), _STAGE2_TABLE[s][k]) for s in LEVELS for k in LEVELS
]


def _check(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    x = float(value)
    if not math.isfinite(x) or not 0.0 <= x <= 1.0:
        raise ValueError(f"{name} must be a finite value in [0, 1], got {value!r}")
    return x


def _infer(rules, inputs):
    """Run Mamdani inference for crisp inputs; return None if no rule fires."""
    aggregated = np.zeros_like(_GRID)
    for labels, consequent in rules:
        # min AND over the antecedent memberships
        strength = min(float(np.interp(x, *_MF[label])) for label, x in zip(labels, inputs))
        if strength > 0.0:
            # clip consequent at rule strength, then max-aggregate
            aggregated = np.maximum(aggregated, np.minimum(strength, _GRID_MU[consequent]))
    total = aggregated.sum()
    if total == 0.0:
        return None
    return float(np.sum(_GRID * aggregated) / total)  # centroid


def assess_threat(s, A, V, I) -> float:
    """Return threat severity q in [0, 1] from anomaly score s, criticality A,
    vulnerability V and impact I (all in [0, 1]).

    Raises TypeError for non-numeric input and ValueError for values outside [0, 1].
    """
    s = _check("s", s)
    A = _check("A", A)
    V = _check("V", V)
    I = _check("I", I)

    K = _infer(_STAGE1_RULES, [A, V, I])
    if K is None:
        K = _NEUTRAL

    q = _infer(_STAGE2_RULES, [s, K])
    if q is None:
        q = _NEUTRAL
    return q
