# Paper 1 — Experiment map

This file maps each finding to its source module, CSV, and filter. Raw CSVs live in `NSA_MM/results/` and are not copied here.

Path convention: all result files are under `NSA_MM/results/`. Experiment modules are under `NSA_MM/`.

## Shared setup
- Dataset `UNSW_NB15.csv`, SHA-256 in [../../publications/RESEARCH_BASELINE.md](../RESEARCH_BASELINE.md).
- Split: stratified 60/20/20; core runs use seed 42; multi-seed runs use seeds 42–51.
- Detector counts m ∈ {50, 100, 200, 500}; metrics euclidean and mahalanobis.

## Cost units and normalization
Follow the conventions in [RESEARCH_BASELINE.md](../RESEARCH_BASELINE.md#cost-conventions):
- **Absolute, split-size:** `economic_results.csv`, `constrained_*.csv`, `sensitivity_*.csv`, `robustness_*.csv`. Costs are totals over the split.
- **Absolute, horizon N = 16,467:** `budget_*.csv`, `reserve_*.csv`, `uncertainty_*.csv`.
- **Per-sample (plus operating/N):** `extended_*.csv`, `prevalence_*.csv`, `break_even_results.csv`, `extended_robustness_*.csv` scenarios A–C.

Do not compare values across these conventions without rescaling.

## Finding → source map

| Finding | Experiment module | CSV source | Filter / columns | Key parameters |
|---|---|---|---|---|
| F01 | `economic_experiment` | `economic_results.csv` | all 8 rows; `savings_pct` | seed 42; c_fn=10; c_fp=1 |
| F01 (10-seed) | `robustness_experiment` | `robustness_summary.csv` | `beta=1.0`, `c_fn=10`; `savings_vs_f1_mean`, `econ_test_cost_mean` | seeds 42–51 |
| F01.1 | `sensitivity_experiment` | `sensitivity_summary.csv` | all 16 rows; `cost_ratio`, `savings_pct` | c_fn ∈ {0.5…100}; m-grid |
| F05 | `sensitivity_experiment`; `robustness_experiment` | `sensitivity_summary.csv`; `robustness_results.csv` | `beta=1.0`; pivot econ_test_cost by metric and seed | c_fn ∈ {1, 10, 100} |
| F02 | `robustness_experiment` | `robustness_results.csv` | `c_fn=10`; per-seed `econ_test_cost` across β | β ∈ {0.1…1.0} |
| F04 | `sensitivity_experiment`; `economic_experiment` | `sensitivity_summary.csv`; `economic_results.csv` | `n_detectors`; selected m | m grid |
| F06 | `prevalence_experiment`; `extended_robustness_experiment` | `prevalence_summary.csv`; `extended_robustness_summary.csv` | scenario `B`, `beta=0.1`; `relative_savings_pct`; scenario `B_max` in results | p ∈ {0.001…0.55} |
| F07 | `break_even_experiment`; `extended_robustness_experiment` | `break_even_results.csv`; `extended_robustness_results.csv` | `selected=1`; scenario `C` | p grid 0.0005–0.02 |
| F07.1 | `break_even_experiment` | `break_even_results.csv` | column `theoretical_lower_bound` | c_detector=5, m_min=50, c_fn=10, c_tp=1 |
| F07.2 | derived | `extended_robustness_results.csv` (scenario `C`) | midpoints ÷ bound | as F07 |
| F07.3 | `break_even_experiment` | `break_even_results.csv` | compare `validation_savings` across `beta` | β ∈ {0.1, 0.4, 1.0} |
| F08 | `budget_experiment`; `extended_robustness_experiment` | `budget_summary.csv`; `extended_robustness_summary.csv` | prevalence 0.05; `net_benefit`, `rosi` | B ∈ {250…4000}; β=0.1 |
| F09 | `extended_robustness_experiment` | `extended_robustness_summary.csv` | scenario `D`; `net_benefit` mean | B ∈ {250…4000} |

## Publication tables (generated)

`build_tables.py` reads the CSVs above and writes `tables/T01`–`T06`. See [tables/README.md](tables/README.md) for filters, denominators and SD convention.

| Table | Findings | Source CSV | Filter |
|---|---|---|---|
| T02_economic_optimization | F01, F01.1, F05 | `robustness_results.csv` | β=1; c_fn ∈ {1, 10, 100} |
| T03a_marginal_returns | F02 | `robustness_results.csv` | c_fn=10; all β intervals |
| T03b_detector_scale | F04 (scale), detector-count reduction | `extended_robustness_results.csv` | scenario A; c_detector ∈ {0, 10} |
| T04_prevalence | F06 | `extended_robustness_results.csv` | scenario B, B_max |
| T05_break_even | F07, F07.1, F07.2, F07.3 | `extended_robustness_results.csv` (C); `break_even_results.csv` | scenario C; selected = 1 |
| T06_budget_rosi | F08, F09 | `extended_robustness_results.csv` | scenario D |

Note: T03b reports the detector-count reduction at c_detector=10 relative to c_detector=0 (7/10 seeds for each metric), and the recall change. It does not cover the economic cost ranking of m.

## Notes on filters and selection
- Core single-split tables (`economic`, `sensitivity`, `prevalence`, `break_even`, `budget`) use seed 42.
- The 10-seed tables (`robustness`, `extended_robustness`) use seeds 42–51; each seed refits the split and detectors independently.
- Selection is validation-only throughout; test columns are evaluation only.
- Summary CSVs are aggregations of the per-seed or per-configuration results. Recompute from the results file when checking a number.
