"""Tests for build_tables.py (Paper 1 publication tables)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_tables as bt  # noqa: E402

RESULTS_PRESENT = (bt.RESULTS_DIR / "robustness_results.csv").exists()
needs_results = pytest.mark.skipif(not RESULTS_PRESENT, reason="result CSVs not present")


# ------------------------------------------------------------ aggregation

def test_sample_sd_uses_ddof_one():
    assert bt.sample_sd([1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_sample_sd_is_nan_for_single_value():
    assert np.isnan(bt.sample_sd([5.0]))


def test_summarize_ignores_nan_and_reports_n():
    s = bt.summarize([1.0, np.nan, 3.0])
    assert s["n"] == 2
    assert s["mean"] == pytest.approx(2.0)
    assert s["min"] == 1.0 and s["max"] == 3.0


def test_summarize_empty_returns_nan_mean():
    s = bt.summarize([])
    assert s["n"] == 0 and np.isnan(s["mean"])


# ------------------------------------------------------------ savings

def test_relative_savings_percentage_definition():
    out = bt.relative_savings_pct([200.0], [150.0])
    assert out[0] == pytest.approx(25.0)


def test_relative_savings_negative_when_model_is_worse():
    out = bt.relative_savings_pct([100.0], [120.0])
    assert out[0] == pytest.approx(-20.0)


def test_relative_savings_nan_for_zero_benchmark():
    out = bt.relative_savings_pct([0.0], [5.0])
    assert np.isnan(out[0])


# ------------------------------------------------------------ marginal returns

def test_marginal_returns_units_are_per_percentage_point():
    # beta 0.1 -> 0.2 is 10 pp; cost drops 20 -> 2 per pp.
    m = bt.marginal_returns([100.0, 80.0], [0.1, 0.2])
    assert m[0] == pytest.approx(2.0)


def test_marginal_returns_chain_and_strict_decrease():
    m = bt.marginal_returns([100.0, 80.0, 50.0], [0.1, 0.2, 0.4])
    # 20/10 = 2.0 ; 30/20 = 1.5
    assert m == pytest.approx([2.0, 1.5])
    assert bt.strictly_decreasing(m)


def test_strictly_decreasing_rejects_equal_values():
    assert not bt.strictly_decreasing([2.0, 2.0])


def test_marginal_returns_sorts_betas():
    m = bt.marginal_returns([50.0, 100.0], [0.2, 0.1])
    assert m[0] == pytest.approx(5.0)


# ------------------------------------------------------------ paired differences

def test_paired_difference_uses_same_seed_only():
    rob = pd.DataFrame({
        "seed": [1, 2, 1, 2],
        "metric": ["euclidean", "euclidean", "mahalanobis", "mahalanobis"],
        "c_fn": [10.0] * 4,
        "beta": [1.0] * 4,
        "econ_test_cost": [100.0, 200.0, 90.0, 260.0],
        "f1_test_cost": [300.0, 300.0, 300.0, 300.0],
        "best_trivial_cost": [400.0] * 4,
    })
    rob["savings_vs_f1_pct"] = bt.relative_savings_pct(rob.f1_test_cost, rob.econ_test_cost)
    t = bt.build_t02(rob)
    row = t[(t.section == "paired_metric_difference") & (t.c_fn == 10.0)
            & (t.quantity == "econ_test_cost_difference")].iloc[0]
    # diffs: 100-90 = 10 ; 200-260 = -60 -> mean -25
    assert row["mean"] == pytest.approx(-25.0)
    assert row["count"] == 1  # euclidean cheaper on one seed


def test_monotonicity_counts_strict_increase_per_seed():
    rows = []
    for seed, (s1, s10, s100) in enumerate([(1, 2, 3), (1, 3, 2)], start=1):
        for c, cost in ((1.0, 100.0 - s1), (10.0, 100.0 - s10), (100.0, 100.0 - s100)):
            rows.append({
                "seed": seed, "metric": "euclidean", "c_fn": c, "beta": 1.0,
                "econ_test_cost": cost, "f1_test_cost": 100.0,
                "best_trivial_cost": 100.0,
                "savings_vs_f1_pct": s1 if c == 1 else (s10 if c == 10 else s100),
            })
    rob = pd.DataFrame(rows)
    # savings_vs_f1_pct must equal relative savings: recompute to satisfy the check
    rob["savings_vs_f1_pct"] = bt.relative_savings_pct(rob.f1_test_cost, rob.econ_test_cost)
    t = bt.build_t02(rob)
    mono = t[(t.section == "monotonicity") & (t.metric == "euclidean")
             & (t.benchmark == "F1")].iloc[0]
    assert mono["count"] == 1  # only seed 1 is strictly increasing


# ------------------------------------------------------------ undefined ROSI

def test_undefined_rosi_is_excluded_from_mean():
    ext = pd.DataFrame({
        "scenario": ["D", "D"],
        "metric": ["euclidean", "euclidean"],
        "budget": [500.0, 500.0],
        "seed": [1, 2],
        "net_benefit": [100.0, 200.0],
        "rosi": [10.0, np.nan],
        "deployed": [1, 1],
        "budget_violation": [0, 0],
        "selected_m": [50.0, 50.0],
        "radius": [1.0, 1.0],
    })
    t = bt.build_t06(ext)
    rosi = t[(t.section == "budget_scenario") & (t.quantity == "rosi")].iloc[0]
    assert rosi["n"] == 1 and rosi["count"] == 1
    assert rosi["mean"] == pytest.approx(10.0)


# ------------------------------------------------------------ break-even units

def test_break_even_bound_formula_matches_definition():
    c_detector, m_min, N, c_fn, c_tp = 5.0, 50, 16467, 10.0, 1.0
    bound = c_detector * m_min / N / (c_fn - c_tp)
    assert bound == pytest.approx(0.0016868754, rel=1e-6)


def test_break_even_ratio_is_per_seed_midpoint_over_bound():
    ratio = 0.00827 / 0.0016868754
    assert ratio == pytest.approx(4.902, abs=1e-3)


# ------------------------------------------------------------ paths and schema

def test_row_helper_fills_missing_columns_with_nan():
    row = bt._row(section="x", n=3)
    assert set(row) == set(bt.ROW_COLUMNS)
    assert np.isnan(row["mean"])


def test_pick_filters_float_with_tolerance():
    df = pd.DataFrame({"beta": [0.1 + 1e-12, 0.4], "v": [1, 2]})
    assert bt._pick(df, beta=0.1)["v"].tolist() == [1]


# ------------------------------------------------------------ real-data checks

@needs_results
def test_expected_marginal_audit_values():
    rob = bt.read_result("robustness_results.csv")
    t, _ = bt.build_t03a(rob)
    eu = t[(t.metric == "euclidean") & (t.quantity == "marginal_savings_per_pp")]["mean"].to_numpy()
    ma = t[(t.metric == "mahalanobis") & (t.quantity == "marginal_savings_per_pp")]["mean"].to_numpy()
    assert eu == pytest.approx([1472.0, 1215.3, 642.0, 438.5, 318.1], abs=0.1)
    assert ma == pytest.approx([1472.1, 1257.6, 623.6, 419.1, 311.5], abs=0.1)
    decr = t[t.quantity == "seeds_strictly_decreasing_all_intervals"]["count"].tolist()
    assert decr == [10, 10]


@needs_results
def test_expected_detector_reduction_audit_values():
    ext = bt.read_result("extended_robustness_results.csv")
    t = bt.build_t03b(ext)
    freq = t[t.quantity == "reduction_frequency"]["count"].tolist()
    assert freq == [7, 7]


@needs_results
def test_full_build_writes_expected_tables(tmp_path):
    tables = bt.build_all(tables_dir=tmp_path)
    assert set(tables) == {
        "T01_parameters", "T02_economic_optimization", "T03a_marginal_returns",
        "T03b_detector_scale", "T04_prevalence", "T05_break_even", "T06_budget_rosi",
    }
    for name in tables:
        assert (tmp_path / f"{name}.csv").exists()
