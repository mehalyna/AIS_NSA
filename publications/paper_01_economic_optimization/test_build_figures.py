"""Tests for build_figures.py (Paper 1 figures)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_figures as bf  # noqa: E402

TABLES_PRESENT = (bf.TABLES_DIR / "T06_budget_rosi.csv").exists()
needs_tables = pytest.mark.skipif(not TABLES_PRESENT, reason="publication tables not present")


# ------------------------------------------------------------ data mapping

def _t02_frame():
    rows = []
    for metric in ("euclidean", "mahalanobis"):
        for bench in ("F1", "best_trivial"):
            for c in (1.0, 10.0, 100.0):
                rows.append({"section": "relative_savings", "metric": metric,
                             "benchmark": bench, "c_fn": c, "mean": c / 10.0,
                             "sd": 0.5, "n": 10, "quantity": "relative_savings_pct"})
    rows.append({"section": "monotonicity", "metric": "euclidean", "benchmark": "F1",
                 "c_fn": np.nan, "mean": np.nan, "sd": np.nan, "n": 10,
                 "quantity": "seeds_strictly_increasing_with_c_fn"})
    return pd.DataFrame(rows)


def test_select_savings_excludes_non_savings_rows_and_keeps_units():
    out = bf.select_savings(_t02_frame())
    assert len(out) == 12
    assert set(out.columns) >= {"metric", "benchmark", "c_fn", "mean", "sd", "n"}
    assert out.loc[out.c_fn == 100.0, "mean"].iloc[0] == pytest.approx(10.0)


def test_select_marginals_builds_interval_labels():
    t03a = pd.DataFrame({
        "section": ["marginal_returns"] * 2,
        "quantity": ["marginal_savings_per_pp"] * 2,
        "metric": ["euclidean", "euclidean"],
        "beta_low": [0.2, 0.1], "beta_high": [0.4, 0.2],
        "mean": [1215.3, 1472.0], "sd": [60.1, 106.8], "n": [10, 10],
    })
    out = bf.select_marginals(t03a, "euclidean")
    assert out["label"].tolist() == ["0.1-0.2", "0.2-0.4"]
    assert out["mean"].tolist() == pytest.approx([1472.0, 1215.3])


def test_select_break_even_returns_bound_and_midpoints():
    t05 = pd.DataFrame({
        "section": ["break_even"] * 3 + ["break_even"],
        "metric": ["euclidean", "euclidean", "euclidean", "mahalanobis"],
        "quantity": ["validation_midpoint", "test_midpoint", "theoretical_lower_bound",
                     "theoretical_lower_bound"],
        "mean": [0.00827, 0.00828, 0.0016868754, 0.0016868754],
        "sd": [0.00037, 0.00037, np.nan, np.nan],
        "min": [0.00765, 0.00765, np.nan, np.nan],
        "max": [0.00895, 0.00875, np.nan, np.nan],
        "n": [10, 10, 1, 1],
    })
    mids, bound = bf.select_break_even(t05)
    assert bound == pytest.approx(0.0016868754)
    assert set(mids["quantity"]) == {"validation_midpoint", "test_midpoint"}
    assert len(mids) == 2


def test_select_break_even_rejects_inconsistent_bounds():
    t05 = pd.DataFrame({
        "section": ["break_even", "break_even"],
        "metric": ["euclidean", "mahalanobis"],
        "quantity": ["theoretical_lower_bound", "theoretical_lower_bound"],
        "mean": [0.001, 0.002], "sd": [np.nan, np.nan],
        "min": [np.nan, np.nan], "max": [np.nan, np.nan], "n": [1, 1],
    })
    with pytest.raises(ValueError):
        bf.select_break_even(t05)


def test_missing_rosi_is_kept_as_nan():
    t06 = pd.DataFrame({
        "section": ["budget_scenario"] * 4,
        "metric": ["euclidean"] * 4,
        "budget": [250.0, 250.0, 500.0, 500.0],
        "quantity": ["net_benefit", "rosi", "net_benefit", "rosi"],
        "mean": [0.0, np.nan, 1428.9, 294.0],
        "sd": [0.0, np.nan, 40.1, 13.7],
        "n": [10, 0, 10, 10],
    })
    out = bf.select_budget(t06)
    row250 = out[out.budget == 250.0].iloc[0]
    assert row250["net_mean"] == 0.0
    assert np.isnan(row250["rosi_mean"])
    assert row250["rosi_n"] == 0


def test_missing_rosi_figure_does_not_plot_nan_points():
    bud = pd.DataFrame({
        "metric": ["euclidean", "euclidean"], "budget": [250.0, 500.0],
        "net_mean": [0.0, 1428.9], "net_sd": [0.0, 40.1],
        "rosi_mean": [np.nan, 294.0], "rosi_sd": [np.nan, 13.7], "rosi_n": [0, 10],
    })
    fig = bf.fig_budget(bud)
    rosi_ax = fig.axes[1]
    plotted = [line for line in rosi_ax.lines if len(line.get_xdata())]
    assert all(np.all(np.isfinite(np.asarray(l.get_ydata(), float))) for l in plotted)
    plt.close(fig)


# ------------------------------------------------------------ axes

def test_savings_figure_uses_log_ratio_axis():
    fig = bf.fig_savings(bf.select_savings(_t02_frame()))
    assert all(ax.get_xscale() == "log" for ax in fig.axes)
    plt.close(fig)


def test_prevalence_figure_uses_log_axis_and_zero_line():
    prev = pd.DataFrame({
        "metric": ["euclidean"] * 3, "prevalence": [0.001, 0.01, 0.1],
        "mean": [-130.0, 3.5, 33.0], "sd": [1.0, 0.5, 3.0], "n": [10, 10, 10],
    })
    fig = bf.fig_prevalence(prev)
    ax = fig.axes[0]
    assert ax.get_xscale() == "log"
    zero_lines = [l for l in ax.lines if np.allclose(l.get_ydata(), 0.0)]
    assert zero_lines
    plt.close(fig)


# ------------------------------------------------------------ outputs

def test_save_figure_writes_three_formats(tmp_path):
    fig = bf.fig_framework()
    paths = bf.save_figure(fig, "F01_framework", tmp_path)
    assert {p.suffix for p in paths} == {".pdf", ".svg", ".png"}
    assert (tmp_path / "F01_framework.pdf").read_bytes()[:4] == b"%PDF"
    assert (tmp_path / "F01_framework.svg").read_text(encoding="utf-8").lstrip().startswith(("<?xml", "<svg"))
    assert (tmp_path / "F01_framework.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@needs_tables
def test_build_all_writes_expected_outputs(tmp_path):
    paths = bf.build_all(figures_dir=tmp_path)
    expected = {f"{name}.{ext}" for name in bf.FIGURE_NAMES for ext in ("pdf", "svg", "png")}
    assert {p.name for p in paths} == expected
    for p in paths:
        assert p.stat().st_size > 0


@needs_tables
def test_png_dpi_is_300(tmp_path):
    paths = bf.build_all(figures_dir=tmp_path)
    png = next(p for p in paths if p.name == "F02_economic_savings.png")
    from matplotlib.image import imread

    img = imread(png)
    # 7.0 x 3.0 inch at 300 dpi -> width 2100 px
    assert img.shape[1] == pytest.approx(2100, abs=2)


# ------------------------------------------------------------ F07 detection behavior

SENS_RESULTS_PRESENT = (bf.RESULTS_DIR / bf.SENSITIVITY_FULL).exists()
needs_sensitivity = pytest.mark.skipif(not SENS_RESULTS_PRESENT,
                                       reason="sensitivity results not present")


def _sens_frame():
    rows = []
    # Two candidate configurations per (ratio, metric): the validation-cheaper one
    # must be chosen even though the other is better on test.
    for ratio in bf.SENSITIVITY_RATIOS:
        for metric in ("euclidean", "mahalanobis"):
            rows.append({"c_fp": 1.0, "c_fn": ratio, "cost_ratio": ratio, "metric": metric,
                         "n_detectors": 50, "radius": 1.0, "validation_cost": 100.0,
                         "tn": 60, "fp": 40, "fn": 10, "tp": 90})
            rows.append({"c_fp": 1.0, "c_fn": ratio, "cost_ratio": ratio, "metric": metric,
                         "n_detectors": 200, "radius": 2.0, "validation_cost": 150.0,
                         "tn": 90, "fp": 10, "fn": 50, "tp": 50})
    return pd.DataFrame(rows)


def test_detection_selection_is_validation_based():
    sel = bf.select_detection_configurations(_sens_frame())
    assert (sel["n_detectors"] == 50).all()  # cheaper on validation, not on test


def test_detection_selection_covers_all_ratios_and_metrics_once():
    sel = bf.select_detection_configurations(_sens_frame())
    assert len(sel) == 16
    assert not sel.duplicated(["cost_ratio", "metric"]).any()
    assert sorted(sel["cost_ratio"].unique()) == list(bf.SENSITIVITY_RATIOS)
    assert set(sel["metric"]) == {"euclidean", "mahalanobis"}


def test_detection_rates_are_percentages_with_defined_denominators():
    sel = bf.select_detection_configurations(_sens_frame())
    row = sel.iloc[0]
    # Row 0 is (ratio 0.5, euclidean, m=50): TN=60, FP=40, FN=10, TP=90, N=200.
    # FPR = FP/(TN+FP) = 40/100 ; alert = (TP+FP)/N = 130/200 = 65%.
    assert row["fpr_pct"] == pytest.approx(40.0)
    assert row["alert_rate_pct"] == pytest.approx(65.0)
    assert row["n"] == 200


def test_detection_selection_excludes_rows_outside_c_fp_one():
    # Row 0 (ratio 0.5, euclidean, m=50) is moved to c_fp=2 and must be ignored, so
    # the only remaining candidate for that group is m=200.
    frame = _sens_frame()
    frame.loc[0, "c_fp"] = 2.0
    sel = bf.select_detection_configurations(frame)
    assert len(sel) == 16
    row = sel[(sel["cost_ratio"] == 0.5) & (sel["metric"] == "euclidean")].iloc[0]
    assert row["n_detectors"] == 200


def test_detection_figure_has_log_axis_eight_ticks_and_ylim():
    sel = bf.select_detection_configurations(_sens_frame())
    fig = bf.fig_detection_behavior(sel)
    assert len(fig.axes) == 2
    for ax in fig.axes:
        assert ax.get_xscale() == "log"
        assert list(ax.get_xticks()) == list(bf.SENSITIVITY_RATIOS)
        assert ax.get_ylim() == (0, 100)
    plt.close(fig)


def test_detection_figure_writes_three_formats(tmp_path):
    sel = bf.select_detection_configurations(_sens_frame())
    paths = bf.save_figure(bf.fig_detection_behavior(sel), "F07_detection_behavior", tmp_path)
    assert {p.suffix for p in paths} == {".pdf", ".svg", ".png"}
    assert (tmp_path / "F07_detection_behavior.pdf").read_bytes()[:4] == b"%PDF"


@needs_sensitivity
def test_real_sensitivity_grid_has_expected_structure():
    full = bf.load_sensitivity_full()
    d = full[full["c_fp"] == 1.0]
    assert set(d["metric"]) == {"euclidean", "mahalanobis"}
    assert sorted(d["cost_ratio"].unique()) == list(bf.SENSITIVITY_RATIOS)
    assert not d.duplicated(["metric", "cost_ratio", "n_detectors"]).any()
    assert (d["tn"] + d["fp"] + d["fn"] + d["tp"] == 16467).all()


@needs_sensitivity
def test_real_selection_matches_reported_summary():
    sel = bf.select_detection_configurations(bf.load_sensitivity_full())
    summ = pd.read_csv(bf.RESULTS_DIR / bf.SENSITIVITY_SUMMARY, encoding="utf-8-sig")
    merged = sel.merge(summ, on=["cost_ratio", "metric"], suffixes=("", "_s"))
    assert len(merged) == 16
    assert (merged["n_detectors"] == merged["n_detectors_s"]).all()
    assert np.allclose(merged["radius"], merged["radius_s"], atol=1e-9)
    assert np.allclose(merged["fpr_pct"], 100 * merged["fpr"], atol=1e-6)
    assert np.allclose(merged["alert_rate_pct"], 100 * merged["alert_rate"], atol=1e-6)


@needs_sensitivity
def test_alert_rate_matches_positive_fraction_not_fpr_or_recall():
    sel = bf.select_detection_configurations(bf.load_sensitivity_full())
    assert np.allclose(sel["alert_rate_pct"], 100 * (sel["tp"] + sel["fp"]) / sel["n"])
    assert not np.allclose(sel["alert_rate_pct"], sel["fpr_pct"])


def test_sensitivity_seed_matches_experiment_default():
    nsa_mm = bf.HERE.parents[1] / "NSA_MM"
    if not (nsa_mm / "baseline_experiment.py").exists():
        pytest.skip("NSA_MM modules not present")
    sys.path.insert(0, str(nsa_mm))
    try:
        import baseline_experiment
    except ImportError as exc:  # missing optional dependency in this environment
        pytest.skip(f"baseline_experiment not importable: {exc}")
    finally:
        sys.path.remove(str(nsa_mm))
    assert bf.SENSITIVITY_SEED == baseline_experiment.RANDOM_STATE == 42
