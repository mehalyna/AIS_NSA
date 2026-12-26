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
