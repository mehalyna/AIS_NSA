"""Build Paper 1 figures from the publication tables (tables/*.csv).

Inputs are the generated tables only; no raw result CSV is read and no model
is refitted. Each figure is written as PDF, SVG and PNG (300 dpi).

Conventions
- Points are 10-seed (or table-defined) means with error bars at +/- SD
  (sample SD, ddof=1). Min/max ranges are shown where the table provides them.
- Undefined ROSI (zero security cost) is kept as missing: it is not plotted.
- Colors: euclidean = C0 (circles), mahalanobis = C1 (squares).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
FIGURES_DIR = HERE / "figures"
DPI = 300

METRIC_STYLE = {
    "euclidean": {"color": "C0", "marker": "o", "label": "Euclidean"},
    "mahalanobis": {"color": "C1", "marker": "s", "label": "Mahalanobis"},
}
BENCH_LABEL = {"F1": "F1-optimal radius", "best_trivial": "Best trivial strategy"}
BENCH_LINESTYLE = {"F1": "-", "best_trivial": "--"}
RESULTS_DIR = HERE.parents[1] / "NSA_MM" / "results"
SENSITIVITY_FULL = "sensitivity_results.csv"
SENSITIVITY_SUMMARY = "sensitivity_summary.csv"
SENSITIVITY_RATIOS = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
SENSITIVITY_SEED = 42  # RANDOM_STATE in baseline_experiment.py, used by the sensitivity run
FIGURE_NAMES = (
    "F01_framework",
    "F02_economic_savings",
    "F03_marginal_returns",
    "F04_prevalence",
    "F05_break_even",
    "F06_budget_rosi",
    "F07_detection_behavior",
)


def _style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "figure.constrained_layout.use": True,
        "savefig.facecolor": "white",
    })


# ------------------------------------------------------------ data mapping

def load_tables(tables_dir: Path = TABLES_DIR) -> dict:
    names = ("T02_economic_optimization", "T03a_marginal_returns", "T04_prevalence",
             "T05_break_even", "T06_budget_rosi")
    return {n: pd.read_csv(tables_dir / f"{n}.csv") for n in names}


def select_savings(t02: pd.DataFrame) -> pd.DataFrame:
    """Relative savings (%) by metric, benchmark and c_fn (mean, sd, n)."""
    d = t02[t02["section"] == "relative_savings"]
    out = d[["metric", "benchmark", "c_fn", "mean", "sd", "n"]].copy()
    return out.sort_values(["metric", "benchmark", "c_fn"]).reset_index(drop=True)


def select_marginals(t03a: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Marginal savings per capacity percentage point for one metric."""
    d = t03a[(t03a["section"] == "marginal_returns")
             & (t03a["quantity"] == "marginal_savings_per_pp")
             & (t03a["metric"] == metric)].copy()
    d["label"] = [f"{lo:.1f}-{hi:.1f}" for lo, hi in zip(d["beta_low"], d["beta_high"])]
    return d[["label", "beta_low", "beta_high", "mean", "sd", "n"]].sort_values("beta_low").reset_index(drop=True)


def select_prevalence(t04: pd.DataFrame) -> pd.DataFrame:
    d = t04[t04["section"] == "prevalence_savings"]
    return d[["metric", "prevalence", "mean", "sd", "n"]].sort_values(
        ["metric", "prevalence"]).reset_index(drop=True)


def select_break_even(t05: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Validation and test midpoints per metric, plus the theoretical bound."""
    b = t05[t05["section"] == "break_even"]
    bound_vals = b.loc[b["quantity"] == "theoretical_lower_bound", "mean"].unique()
    if len(bound_vals) != 1:
        raise ValueError("expected one unique theoretical_lower_bound value")
    bound = float(bound_vals[0])
    mids = b[b["quantity"].isin(["validation_midpoint", "test_midpoint"])]
    return mids[["metric", "quantity", "mean", "sd", "min", "max", "n"]].reset_index(drop=True), bound


def select_budget(t06: pd.DataFrame) -> pd.DataFrame:
    """Net benefit and ROSI by metric and budget. Undefined ROSI stays NaN."""
    d = t06[t06["section"] == "budget_scenario"]
    net = d[d["quantity"] == "net_benefit"].set_index(["metric", "budget"])
    rosi = d[d["quantity"] == "rosi"].set_index(["metric", "budget"])
    out = pd.DataFrame({
        "net_mean": net["mean"], "net_sd": net["sd"],
        "rosi_mean": rosi["mean"], "rosi_sd": rosi["sd"], "rosi_n": rosi["n"],
    }).reset_index()
    return out.sort_values(["metric", "budget"]).reset_index(drop=True)


# ------------------------------------------------------------ figures

def fig_framework():
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    ax.set_axis_off()
    ax.set_xlim(-0.1, 7.7)
    ax.set_ylim(0, 3)
    steps = [
        "Economic inputs\nc_fp, c_fn, c_tp\nc_detector, p",
        "AIS detector\nconfiguration\nmetric, m, radius",
        "Economic cost\nmodel\nexpected cost, net\nbenefit, ROSI",
        "Constrained\noptimization\nalert limit beta,\nbudget B, reserve",
        "Managerial\ndecisions\ndeploy, threshold,\ndetector count",
    ]
    w, h, gap = 1.35, 1.9, 0.2
    for i, text in enumerate(steps):
        x = 0.025 + i * (w + gap)
        box = matplotlib.patches.FancyBboxPatch(
            (x, 0.55), w, h, boxstyle="round,pad=0.04", linewidth=0.8,
            edgecolor="0.25", facecolor="white")
        ax.add_patch(box)
        ax.text(x + w / 2, 0.55 + h / 2, text, ha="center", va="center", fontsize=6.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 1.5), xytext=(x + w + 0.02, 1.5),
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="0.25"))
    return fig


def fig_savings(savings: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, bench in zip(axes, ("F1", "best_trivial")):
        for metric, st in METRIC_STYLE.items():
            d = savings[(savings["metric"] == metric) & (savings["benchmark"] == bench)]
            d = d.sort_values("c_fn")
            ax.errorbar(d["c_fn"], d["mean"], yerr=d["sd"].fillna(0),
                        color=st["color"], marker=st["marker"], capsize=3,
                        linestyle=BENCH_LINESTYLE[bench], label=st["label"])
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1", "10", "100"])
        ax.set_title(BENCH_LABEL[bench])
        ax.set_xlabel("Cost ratio c_fn / c_fp (log scale)")
    axes[0].set_ylabel("Relative savings (%)")
    axes[0].legend(loc="best", frameon=False)
    return fig


def fig_marginal(marg_by_metric: dict):
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    labels = None
    for metric, st in METRIC_STYLE.items():
        d = marg_by_metric[metric]
        labels = d["label"].tolist()
        x = np.arange(len(d)) + (-0.06 if metric == "euclidean" else 0.06)
        ax.errorbar(x, d["mean"], yerr=d["sd"].fillna(0), color=st["color"],
                    marker=st["marker"], linestyle="none", capsize=3, label=st["label"])
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Capacity interval beta (fraction of test rows)")
    ax.set_ylabel("Marginal savings per percentage point\n(absolute cost units)")
    ax.legend(loc="upper right", frameon=False)
    return fig


def fig_prevalence(prev: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for metric, st in METRIC_STYLE.items():
        d = prev[prev["metric"] == metric].sort_values("prevalence")
        ax.errorbar(d["prevalence"], d["mean"], yerr=d["sd"].fillna(0), color=st["color"],
                    marker=st["marker"], capsize=3, label=st["label"])
    ax.axhline(0.0, color="0.3", linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlabel("Attack prevalence p (log scale)")
    ax.set_ylabel("Relative savings vs best trivial (%)")
    ax.legend(loc="lower right", frameon=False)
    return fig


def fig_break_even(mids: pd.DataFrame, bound: float):
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    positions = {("euclidean", "validation_midpoint"): 0,
                 ("euclidean", "test_midpoint"): 1,
                 ("mahalanobis", "validation_midpoint"): 2,
                 ("mahalanobis", "test_midpoint"): 3}
    names = {0: "Euclidean\nvalidation", 1: "Euclidean\ntest",
             2: "Mahalanobis\nvalidation", 3: "Mahalanobis\ntest"}
    ax.axhline(bound, color="0.2", linestyle="--", linewidth=1.0,
               label=f"Theoretical lower bound ({bound:.6f})")
    for _, r in mids.iterrows():
        pos = positions[(r["metric"], r["quantity"])]
        color = METRIC_STYLE[r["metric"]]["color"]
        marker = METRIC_STYLE[r["metric"]]["marker"]
        ax.errorbar(pos, r["mean"], yerr=r["sd"], color=color, marker=marker,
                    capsize=4, linestyle="none")
        ax.plot([pos, pos], [r["min"], r["max"]], color=color, linewidth=0.8, alpha=0.6)
        ax.plot([pos - 0.08, pos + 0.08], [r["min"], r["min"]], color=color, linewidth=0.8)
        ax.plot([pos - 0.08, pos + 0.08], [r["max"], r["max"]], color=color, linewidth=0.8)
    ax.set_xticks(list(names.keys()))
    ax.set_xticklabels([names[k] for k in names])
    ax.set_ylabel("Break-even prevalence p")
    ax.set_ylim(0.0010, 0.0100)
    ax.legend(loc="center right", frameon=False)
    return fig


def fig_budget(bud: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    budgets = sorted(bud["budget"].unique())
    pos = {b: i for i, b in enumerate(budgets)}  # categorical, evenly spaced
    for metric, st in METRIC_STYLE.items():
        d = bud[bud["metric"] == metric].sort_values("budget")
        x = [pos[b] for b in d["budget"]]
        axes[0].errorbar(x, d["net_mean"], yerr=d["net_sd"].fillna(0),
                         color=st["color"], marker=st["marker"], capsize=3, label=st["label"])
        # NaN ROSI values are not plotted: missing, not zero.
        r = d.dropna(subset=["rosi_mean"])
        axes[1].errorbar([pos[b] for b in r["budget"]], r["rosi_mean"],
                         yerr=r["rosi_sd"].fillna(0),
                         color=st["color"], marker=st["marker"], capsize=3, label=st["label"])
    axes[0].set_ylabel("Net benefit (absolute, horizon N=16,467)")
    axes[1].set_ylabel("ROSI (%)")
    for ax in axes:
        ax.set_xlabel("Security budget B (evenly spaced categories)")
        ax.set_xticks(list(pos.values()))
        ax.set_xticklabels([f"{int(b)}" for b in budgets])
    axes[0].legend(loc="lower right", frameon=False)
    return fig


def load_sensitivity_full(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Raw sensitivity grid (one row per metric, cost ratio and detector count).

    Read directly because the publication tables do not carry FP/TN/FN/TP counts.
    """
    return pd.read_csv(results_dir / SENSITIVITY_FULL, encoding="utf-8-sig")


def select_detection_configurations(full: pd.DataFrame) -> pd.DataFrame:
    """Validation-selected configuration per (cost ratio, metric).

    Lowest validation cost wins; ties go to the smaller detector count, as in
    sensitivity_experiment.select_best_configurations. Test columns are not used.
    FPR and alert rate are recomputed from the confusion counts:
      FPR        = FP / (TN + FP)          (share of normal samples flagged)
      alert rate = (TP + FP) / N           (share of all samples flagged positive)
    """
    d = full[full["c_fp"].astype(float) == 1.0]
    ordered = d.sort_values(["cost_ratio", "metric", "validation_cost", "n_detectors"],
                            kind="mergesort")
    best = ordered.groupby(["cost_ratio", "metric"], as_index=False, sort=False).head(1)
    n = best["tn"] + best["fp"] + best["fn"] + best["tp"]
    out = pd.DataFrame({
        "cost_ratio": best["cost_ratio"].astype(float).to_numpy(),
        "metric": best["metric"].to_numpy(),
        "n_detectors": best["n_detectors"].astype(int).to_numpy(),
        "radius": best["radius"].astype(float).to_numpy(),
        "validation_cost": best["validation_cost"].astype(float).to_numpy(),
        "tn": best["tn"].astype(int).to_numpy(),
        "fp": best["fp"].astype(int).to_numpy(),
        "fn": best["fn"].astype(int).to_numpy(),
        "tp": best["tp"].astype(int).to_numpy(),
        "n": n.astype(int).to_numpy(),
    })
    out["fpr_pct"] = 100.0 * out["fp"] / (out["tn"] + out["fp"])
    out["alert_rate_pct"] = 100.0 * (out["tp"] + out["fp"]) / out["n"]
    return out.sort_values(["metric", "cost_ratio"]).reset_index(drop=True)


def fig_detection_behavior(sel: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True)
    specs = (
        (axes[0], "fpr_pct", "False positive rate", "False positive rate (%)", "upper left"),
        (axes[1], "alert_rate_pct", "Alert rate", "Alert rate (%)", "lower right"),
    )
    for ax, col, title, ylabel, legend_loc in specs:
        for metric, st in METRIC_STYLE.items():
            d = sel[sel["metric"] == metric].sort_values("cost_ratio")
            ax.plot(d["cost_ratio"], d[col], color=st["color"], marker=st["marker"],
                    linestyle="-", label=st["label"])
        ax.set_xscale("log")
        ax.set_xticks(list(SENSITIVITY_RATIOS))
        ax.set_xticklabels([f"{r:g}" for r in SENSITIVITY_RATIOS], fontsize=7)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0, 100)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Cost ratio c_fn / c_fp (log scale)")
        ax.legend(loc=legend_loc, frameon=False)
    return fig


# ------------------------------------------------------------ output

def save_figure(fig, stem: str, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "svg", "png"):
        p = figures_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=DPI, format=ext, facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def build_all(tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR,
              results_dir: Path = RESULTS_DIR) -> list[Path]:
    _style()
    t = load_tables(tables_dir)
    mids, bound = select_break_even(t["T05_break_even"])
    marg = {m: select_marginals(t["T03a_marginal_returns"], m) for m in METRIC_STYLE}
    detection = select_detection_configurations(load_sensitivity_full(results_dir))
    written = []
    written += save_figure(fig_detection_behavior(detection), "F07_detection_behavior",
                           figures_dir)
    written += save_figure(fig_framework(), "F01_framework", figures_dir)
    written += save_figure(fig_savings(select_savings(t["T02_economic_optimization"])),
                           "F02_economic_savings", figures_dir)
    written += save_figure(fig_marginal(marg), "F03_marginal_returns", figures_dir)
    written += save_figure(fig_prevalence(select_prevalence(t["T04_prevalence"])),
                           "F04_prevalence", figures_dir)
    written += save_figure(fig_break_even(mids, bound), "F05_break_even", figures_dir)
    written += save_figure(fig_budget(select_budget(t["T06_budget_rosi"])),
                           "F06_budget_rosi", figures_dir)
    return written


def main() -> None:
    paths = build_all()
    for p in paths:
        print(p.relative_to(HERE))


if __name__ == "__main__":
    main()
