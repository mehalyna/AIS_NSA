"""Build Paper 1 publication tables from existing experiment CSVs.

Read-only: no model is fitted and no experiment is rerun. Inputs are the
result CSVs in NSA_MM/results/. The dataset file is hashed only to record
its identity in T01.

Units and conventions
- Absolute costs (robustness, extended_robustness scenarios A/C/D) are totals
  over the stated horizon (test split n=16,467 or horizon N=16,467 for
  budget and expected-cost tables). Do not compare them with per-sample values.
- Per-sample costs (break-even, prevalence per-sample columns) are stated as such.
- Relative savings (%) = 100 * (benchmark - model) / benchmark.
- SD is the sample standard deviation (ddof=1). Undefined SD (n<2) is NaN.
- Marginal returns: cost units per percentage point of capacity beta,
  (cost_a - cost_b) / ((beta_b - beta_a) * 100).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS_DIR = REPO_ROOT / "NSA_MM" / "results"
DATASET_PATH = REPO_ROOT / "UNSW_NB15.csv"
TABLES_DIR = HERE / "tables"

METRICS = ("euclidean", "mahalanobis")
CHECK_TOL = 1e-6
ROW_COLUMNS = [
    "section", "metric", "c_fn", "benchmark", "prevalence", "beta_low",
    "beta_high", "budget", "quantity", "n", "mean", "sd", "min", "max",
    "count", "count_rule", "unit", "denominator",
]


# ---------------------------------------------------------------- helpers

def read_result(name: str, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    return pd.read_csv(results_dir / name, encoding="utf-8-sig")


def sample_sd(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 2:
        return float("nan")
    return float(np.std(arr, ddof=1))


def summarize(values) -> dict:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "min": np.nan, "max": np.nan}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": sample_sd(arr),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def relative_savings_pct(benchmark_cost, model_cost) -> np.ndarray:
    """100 * (benchmark - model) / benchmark; NaN where benchmark is zero."""
    b = np.asarray(benchmark_cost, dtype=float)
    m = np.asarray(model_cost, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 * (b - m) / b
    return np.where(b == 0, np.nan, out)


def marginal_returns(costs, betas) -> np.ndarray:
    """Cost savings per capacity percentage point between consecutive betas."""
    c = np.asarray(costs, dtype=float)
    b = np.asarray(betas, dtype=float)
    order = np.argsort(b)
    c, b = c[order], b[order]
    delta_pp = np.diff(b) * 100.0
    return (c[:-1] - c[1:]) / delta_pp


def strictly_decreasing(values) -> bool:
    v = np.asarray(values, dtype=float)
    return bool(np.all(np.diff(v) < 0))


def _row(**kwargs) -> dict:
    base = {col: np.nan for col in ROW_COLUMNS}
    base.update({k: v for k, v in kwargs.items()})
    return base


def _check_close(name: str, computed, reported) -> None:
    computed = np.asarray(computed, dtype=float)
    reported = np.asarray(reported, dtype=float)
    if not np.allclose(computed, reported, atol=CHECK_TOL, equal_nan=True):
        raise ValueError(f"consistency check failed: {name}")


def _pick(df: pd.DataFrame, **conds) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    for col, val in conds.items():
        if isinstance(val, float):
            mask &= np.isclose(df[col].astype(float), val)
        else:
            mask &= df[col] == val
    return df[mask]


# ---------------------------------------------------------------- T02

def build_t02(rob: pd.DataFrame) -> pd.DataFrame:
    """Economic optimization at beta=1 for c_fn in {1, 10, 100}."""
    rows = []
    d = _pick(rob, beta=1.0)
    c_fns = (1.0, 10.0, 100.0)
    savings_by = {}
    for metric in METRICS:
        for c in c_fns:
            sub = _pick(d, metric=metric, c_fn=c).sort_values("seed")
            econ = sub["econ_test_cost"].to_numpy(float)
            rel_f1 = relative_savings_pct(sub["f1_test_cost"], econ)
            rel_triv = relative_savings_pct(sub["best_trivial_cost"], econ)
            _check_close(f"savings_vs_f1_pct {metric} c_fn={c}",
                         rel_f1, sub["savings_vs_f1_pct"])
            savings_by[(metric, c, "f1")] = pd.Series(rel_f1, index=sub["seed"].to_numpy())
            savings_by[(metric, c, "trivial")] = pd.Series(rel_triv, index=sub["seed"].to_numpy())
            for bench, vals, denom in (
                ("F1", rel_f1, "F1 test cost (per seed)"),
                ("best_trivial", rel_triv, "best trivial test cost (per seed)"),
            ):
                s = summarize(vals)
                rows.append(_row(
                    section="relative_savings", metric=metric, c_fn=c,
                    benchmark=bench, quantity="relative_savings_pct",
                    n=s["n"], mean=s["mean"], sd=s["sd"], min=s["min"],
                    max=s["max"], count=int(np.sum(vals > 0)),
                    count_rule="seeds with savings > 0", unit="percent",
                    denominator=denom,
                ))

    # Monotonicity across c_fn (per seed, strict increase 1 -> 10 -> 100).
    for metric in METRICS:
        for bench, key in (("F1", "f1"), ("best_trivial", "trivial")):
            wide = pd.concat(
                [savings_by[(metric, c, key)].rename(c) for c in c_fns], axis=1
            ).dropna()
            inc = (wide[1.0] < wide[10.0]) & (wide[10.0] < wide[100.0])
            rows.append(_row(
                section="monotonicity", metric=metric, benchmark=bench,
                quantity="seeds_strictly_increasing_with_c_fn",
                n=int(len(inc)), count=int(inc.sum()),
                count_rule="seeds with savings(1) < savings(10) < savings(100)",
                unit="count", denominator="seeds",
            ))

    # Paired metric difference (euclidean - mahalanobis) per c_fn.
    for c in c_fns:
        e = _pick(d, metric="euclidean", c_fn=c).sort_values("seed").set_index("seed")
        m = _pick(d, metric="mahalanobis", c_fn=c).sort_values("seed").set_index("seed")
        diff = (e["econ_test_cost"] - m["econ_test_cost"].reindex(e.index)).to_numpy(float)
        s = summarize(diff)
        rows.append(_row(
            section="paired_metric_difference", c_fn=c,
            metric="euclidean_minus_mahalanobis", quantity="econ_test_cost_difference",
            n=s["n"], mean=s["mean"], sd=s["sd"], min=s["min"], max=s["max"],
            count=int(np.sum(diff < 0)),
            count_rule="seeds where euclidean is cheaper (diff < 0)",
            unit="absolute cost", denominator="absolute test cost over test split",
        ))
        rows.append(_row(
            section="paired_metric_difference", c_fn=c,
            metric="euclidean_minus_mahalanobis", quantity="ties",
            n=s["n"], count=int(np.sum(diff == 0)),
            count_rule="seeds with equal cost", unit="count", denominator="seeds",
        ))
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


# ---------------------------------------------------------------- T03a

def build_t03a(rob: pd.DataFrame) -> pd.DataFrame:
    """Marginal savings per capacity percentage point at c_fn=10."""
    rows = []
    d = _pick(rob, c_fn=10.0)
    chains = {}
    for metric in METRICS:
        sub = _pick(d, metric=metric)
        betas = sorted(sub["beta"].unique())
        by_seed = {}
        for seed, g in sub.groupby("seed"):
            g = g.sort_values("beta")
            by_seed[seed] = marginal_returns(g["econ_test_cost"], g["beta"])
        mat = np.array([by_seed[s] for s in sorted(by_seed)])  # seeds x intervals
        chain_ok = np.array([strictly_decreasing(r) for r in mat])
        chains[metric] = mat
        for j in range(mat.shape[1]):
            lo, hi = betas[j], betas[j + 1]
            s = summarize(mat[:, j])
            nxt = (mat[:, j] > mat[:, j + 1]).sum() if j + 1 < mat.shape[1] else np.nan
            rows.append(_row(
                section="marginal_returns", metric=metric, c_fn=10.0,
                beta_low=lo, beta_high=hi,
                quantity="marginal_savings_per_pp", n=s["n"], mean=s["mean"],
                sd=s["sd"], min=s["min"], max=s["max"],
                count=int(nxt) if not np.isnan(nxt) else np.nan,
                count_rule="seeds where this interval's marginal > next interval's (strict)"
                if j + 1 < mat.shape[1] else "not applicable (last interval)",
                unit="absolute cost per percentage point of beta",
                denominator="(cost_a - cost_b) / ((beta_b - beta_a) * 100)",
            ))
        rows.append(_row(
            section="marginal_returns", metric=metric, c_fn=10.0,
            quantity="seeds_strictly_decreasing_all_intervals",
            n=int(len(chain_ok)), count=int(chain_ok.sum()),
            count_rule="seeds where all four consecutive marginals strictly decrease",
            unit="count", denominator="seeds",
        ))
    return pd.DataFrame(rows, columns=ROW_COLUMNS), chains


# ---------------------------------------------------------------- T03b

def build_t03b(ext: pd.DataFrame) -> pd.DataFrame:
    """Scenario A: detector-count reduction and recall change, c_detector 0 -> 10."""
    rows = []
    a = ext[ext["scenario"] == "A"]
    for metric in METRICS:
        base = _pick(a, metric=metric, c_detector=0.0).set_index("seed")
        cd10 = _pick(a, metric=metric, c_detector=10.0).set_index("seed")
        seeds = sorted(set(base.index) & set(cd10.index))
        m0 = base.loc[seeds, "selected_m"].to_numpy(float)
        m10 = cd10.loc[seeds, "selected_m"].to_numpy(float)
        reduced = m10 < m0
        _check_close(f"detector_count_reduction {metric}",
                     reduced.astype(float),
                     cd10.loc[seeds, "detector_count_reduction"].to_numpy(float))
        rows.append(_row(
            section="detector_reduction", metric=metric, c_fn=10.0,
            quantity="reduction_frequency", n=len(seeds), count=int(reduced.sum()),
            mean=float(reduced.mean()), count_rule="seeds with selected_m(c_d=10) < selected_m(c_d=0)",
            unit="fraction of seeds", denominator="seeds (scenario A, reserve/capacity beta=0.1)",
        ))
        delta_recall = (cd10.loc[seeds, "test_recall"] - base.loc[seeds, "test_recall"]).to_numpy(float)
        _check_close(f"recall_change_vs_cd0 {metric}", delta_recall,
                     cd10.loc[seeds, "recall_change_vs_cd0"].to_numpy(float))
        s = summarize(delta_recall)
        rows.append(_row(
            section="recall_change", metric=metric, c_fn=10.0,
            quantity="test_recall_change_cd10_minus_cd0", n=s["n"], mean=s["mean"],
            sd=s["sd"], min=s["min"], max=s["max"],
            count=int(np.sum(delta_recall < 0)),
            count_rule="seeds with recall decrease (diff < 0)",
            unit="fraction (recall units)", denominator="test positives",
        ))
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


# ---------------------------------------------------------------- T04

def build_t04(ext: pd.DataFrame) -> pd.DataFrame:
    """Prevalence scenarios (scenario B, 10 seeds) and argmax frequency (B_max)."""
    rows = []
    b = ext[ext["scenario"] == "B"]
    for metric in METRICS:
        sub = _pick(b, metric=metric)
        for p in sorted(sub["prevalence"].dropna().unique()):
            vals = _pick(sub, prevalence=float(p))["relative_savings_pct"]
            s = summarize(vals)
            rows.append(_row(
                section="prevalence_savings", metric=metric, prevalence=float(p),
                quantity="relative_savings_pct", n=s["n"], mean=s["mean"],
                sd=s["sd"], min=s["min"], max=s["max"],
                count=int(np.sum(np.asarray(vals) > 0)),
                count_rule="seeds with relative savings > 0", unit="percent",
                denominator="best trivial test cost (per seed)",
            ))
        bm = ext[ext["scenario"] == "B_max"]
        bm = _pick(bm, metric=metric)
        at_peak = np.isclose(bm["argmax_prevalence"].astype(float), 0.1)
        rows.append(_row(
            section="max_savings_frequency", metric=metric, prevalence=0.1,
            quantity="argmax_prevalence_equals_0.1", n=int(len(bm)),
            count=int(at_peak.sum()), mean=float(at_peak.mean()),
            count_rule="seeds whose maximum-savings prevalence is 0.1",
            unit="fraction of seeds", denominator="seeds",
        ))
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


# ---------------------------------------------------------------- T05

def build_t05(ext: pd.DataFrame, be: pd.DataFrame) -> pd.DataFrame:
    """Break-even midpoints (scenario C), bound, and F07.3 check (break_even grid)."""
    rows = []
    c = ext[ext["scenario"] == "C"]
    bounds = be["theoretical_lower_bound"].dropna().unique()
    if len(bounds) != 1:
        raise ValueError("expected one theoretical lower bound value")
    bound = float(bounds[0])
    for metric in METRICS:
        sub = _pick(c, metric=metric)
        mv = sub["midpoint_validation"].to_numpy(float)
        mt = sub["midpoint_test"].to_numpy(float)
        for label, arr in (("validation_midpoint", mv), ("test_midpoint", mt)):
            s = summarize(arr)
            rows.append(_row(
                section="break_even", metric=metric, quantity=label,
                n=s["n"], mean=s["mean"], sd=s["sd"], min=s["min"], max=s["max"],
                count=int(np.sum(~np.isnan(arr))), count_rule="seeds with a finite midpoint",
                unit="prevalence (fraction of rows that are attacks)",
                denominator="prevalence grid 0.0005-0.02, step 0.0001",
            ))
        n_val = sub["n_validation_crossings"].to_numpy(float)
        n_test = sub["n_test_crossings"].to_numpy(float)
        rows.append(_row(
            section="break_even", metric=metric, quantity="crossing_counts",
            n=int(len(sub)), count=int(np.sum(n_val == 1) + 0),
            mean=float(np.mean(n_val)), min=float(np.min(n_val)), max=float(np.max(n_val)),
            count_rule="seeds with exactly one validation crossing (test crossings: see next row)",
            unit="crossings per seed", denominator="seeds",
        ))
        rows.append(_row(
            section="break_even", metric=metric, quantity="test_crossing_counts",
            n=int(len(sub)), count=int(np.sum(n_test == 1)),
            mean=float(np.mean(n_test)), min=float(np.min(n_test)), max=float(np.max(n_test)),
            count_rule="seeds with exactly one test crossing",
            unit="crossings per seed", denominator="seeds",
        ))
        rows.append(_row(
            section="break_even", metric=metric, quantity="theoretical_lower_bound",
            n=1, mean=bound, unit="prevalence",
            denominator="c_detector*m_min/N / (c_fn - c_tp), m_min=50, N=16467, c_detector=5, c_fn=10, c_tp=1",
        ))
        ratio_val = mv / bound
        s = summarize(ratio_val)
        rows.append(_row(
            section="break_even", metric=metric, quantity="empirical_to_theoretical_ratio_validation",
            n=s["n"], mean=s["mean"], sd=s["sd"], min=s["min"], max=s["max"],
            unit="ratio (per-seed midpoint / bound)", denominator="bound from theoretical_lower_bound",
        ))
    rows.extend(build_t05_f073(be, bound))
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


def build_t05_f073(be: pd.DataFrame, bound: float) -> list[dict]:
    """F07.3 check: capacity vs validation-savings sign near the break-even region."""
    out = []
    sel = be[be["selected"] == 1]
    for metric in METRICS:
        sm = _pick(sel, metric=metric)
        # Per (prevalence): sign of validation_savings across beta.
        piv = sm.pivot_table(index="prevalence", columns="beta", values="validation_savings")
        signs = np.sign(piv.to_numpy(float))
        agree = np.all(signs == signs[:, [0]], axis=1)
        out.append(_row(
            section="F07.3", metric=metric,
            quantity="prevalence_points_sign_identical_across_beta",
            n=int(len(agree)), count=int(agree.sum()),
            count_rule="prevalence points where sign(validation_savings) is equal for all betas",
            unit="count", denominator="prevalence grid points (selected m)",
        ))
        # Near-threshold window: alert rates vs the smallest beta.
        window = sm[(sm["prevalence"] >= 0.0075 - 1e-12) & (sm["prevalence"] <= 0.009 + 1e-12)]
        alert = window["test_expected_alert_rate"].to_numpy(float)
        bmin = float(window["beta"].min())
        out.append(_row(
            section="F07.3", metric=metric,
            quantity="max_expected_alert_rate_in_window",
            n=int(len(alert)), mean=float(alert.mean()), max=float(alert.max()),
            count=int(window["capacity_violation"].astype(float).fillna(0).sum()),
            count_rule="rows in window with capacity_violation == 1",
            unit="alert rate (fraction of test rows)",
            denominator=f"window prevalence 0.0075-0.009; smallest beta {bmin}",
            beta_low=bmin,
        ))
    return out


# ---------------------------------------------------------------- T06

def build_t06(ext: pd.DataFrame) -> pd.DataFrame:
    """Budget scenarios (scenario D, 10 seeds)."""
    rows = []
    d = ext[ext["scenario"] == "D"]
    for metric in METRICS:
        sub = _pick(d, metric=metric)
        for B in sorted(sub["budget"].dropna().unique()):
            g = _pick(sub, budget=float(B))
            net = summarize(g["net_benefit"])
            rosi_vals = g["rosi"].to_numpy(float)
            rosi = summarize(rosi_vals)
            rows.append(_row(
                section="budget_scenario", metric=metric, budget=float(B),
                quantity="net_benefit", n=net["n"], mean=net["mean"], sd=net["sd"],
                min=net["min"], max=net["max"],
                count=int(g["deployed"].astype(float).sum()),
                count_rule="seeds where the configuration is deployed",
                unit="absolute net benefit over horizon N=16467",
                denominator="baseline_loss - total_cost",
            ))
            rows.append(_row(
                section="budget_scenario", metric=metric, budget=float(B),
                quantity="rosi", n=rosi["n"], mean=rosi["mean"], sd=rosi["sd"],
                min=rosi["min"], max=rosi["max"],
                count=int(np.sum(~np.isnan(rosi_vals))),
                count_rule="defined ROSI rows (security_cost > 0); undefined rows excluded",
                unit="percent", denominator="100 * net_benefit / security_cost",
            ))
            rows.append(_row(
                section="budget_scenario", metric=metric, budget=float(B),
                quantity="budget_violation_frequency", n=int(len(g)),
                count=int(g["budget_violation"].astype(float).sum()),
                mean=float(g["budget_violation"].astype(float).mean()),
                count_rule="seeds with security cost above budget on test",
                unit="fraction of seeds", denominator="seeds",
            ))
    for metric in METRICS:
        b2 = _pick(_pick(d, metric=metric), budget=2000.0).sort_values("seed").set_index("seed")
        b4 = _pick(_pick(d, metric=metric), budget=4000.0).sort_values("seed").set_index("seed")
        seeds = sorted(set(b2.index) & set(b4.index))
        diff = (b4.loc[seeds, "net_benefit"] - b2.loc[seeds, "net_benefit"]).to_numpy(float)
        identical = (
            (b4.loc[seeds, "selected_m"].to_numpy(float) == b2.loc[seeds, "selected_m"].to_numpy(float))
            & np.isclose(b4.loc[seeds, "radius"].to_numpy(float), b2.loc[seeds, "radius"].to_numpy(float))
        )
        s = summarize(diff)
        rows.append(_row(
            section="paired_budget_change", metric=metric, budget=4000.0,
            quantity="net_benefit_change_4000_minus_2000", n=s["n"], mean=s["mean"],
            sd=s["sd"], min=s["min"], max=s["max"], count=int(np.sum(diff > 0)),
            count_rule="seeds with positive net-benefit gain",
            unit="absolute net benefit over horizon N=16467", denominator="seeds",
        ))
        rows.append(_row(
            section="paired_budget_change", metric=metric, budget=4000.0,
            quantity="identical_configuration_count", n=len(seeds), count=int(identical.sum()),
            count_rule="seeds where selected_m and radius are equal at B=2000 and B=4000",
            unit="count", denominator="seeds",
        ))
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


# ---------------------------------------------------------------- T01

def build_t01(rob: pd.DataFrame, be: pd.DataFrame, ext: pd.DataFrame, dataset: Path) -> pd.DataFrame:
    rows = []

    def add(name, value, unit, source, note=""):
        rows.append({"parameter": name, "value": value, "unit": unit,
                     "source": source, "note": note})

    add("c_fp", float(be["c_fp"].unique()[0]), "absolute cost per FP", "break_even_results.csv")
    add("c_fn", ",".join(str(x) for x in sorted(rob["c_fn"].unique())), "absolute cost per FN",
        "robustness_results.csv", "robustness grid")
    add("c_tp", float(be["c_tp"].unique()[0]), "absolute cost per TP", "break_even_results.csv")
    add("c_detector", float(be["c_detector"].unique()[0]), "cost per detector", "break_even_results.csv")
    add("horizon_N", int(be["horizon"].unique()[0]), "rows", "break_even_results.csv")
    add("beta_grid", ",".join(str(x) for x in sorted(rob["beta"].unique())),
        "alert-rate limit (fraction of test rows)", "robustness_results.csv")
    add("detector_counts", ",".join(str(int(x)) for x in sorted(be["n_detectors"].unique())),
        "detectors", "break_even_results.csv")
    add("seeds", f"{int(rob['seed'].min())}-{int(rob['seed'].max())}", "seeds",
        "robustness_results.csv", f"{rob['seed'].nunique()} seeds")
    add("metrics", ",".join(sorted(rob["metric"].unique())), "", "robustness_results.csv")
    add("m_min_for_bound", int(be["n_detectors"].min()), "detectors",
        "break_even_results.csv", "smallest detector count in the grid, used in the bound")
    add("prevalence_grid", "0.0005-0.02 step 0.0001", "fraction attack",
        "break_even_results.csv")
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest() if dataset.exists() else "missing"
    add("dataset_sha256", digest, "", str(dataset.name), "hashed from input file; only non-CSV input read")
    return pd.DataFrame(rows, columns=["parameter", "value", "unit", "source", "note"])


# ---------------------------------------------------------------- main

def build_all(results_dir: Path = RESULTS_DIR, tables_dir: Path = TABLES_DIR,
              dataset: Path = DATASET_PATH) -> dict:
    rob = read_result("robustness_results.csv", results_dir)
    ext = read_result("extended_robustness_results.csv", results_dir)
    be = read_result("break_even_results.csv", results_dir)
    t03a, _ = build_t03a(rob)
    tables = {
        "T01_parameters": build_t01(rob, be, ext, dataset),
        "T02_economic_optimization": build_t02(rob),
        "T03a_marginal_returns": t03a,
        "T03b_detector_scale": build_t03b(ext),
        "T04_prevalence": build_t04(ext),
        "T05_break_even": build_t05(ext, be),
        "T06_budget_rosi": build_t06(ext),
    }
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(tables_dir / f"{name}.csv", index=False)
    return tables


def main() -> None:
    tables = build_all()
    for name, df in tables.items():
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
