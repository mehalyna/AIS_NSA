# Paper 2 — Experiment map

Raw CSVs live in `NSA_MM/results/` and are not copied here. Shared setup and cost conventions are in [../RESEARCH_BASELINE.md](../RESEARCH_BASELINE.md).

| Finding | Module | CSV | Filter / columns | Parameters |
|---|---|---|---|---|
| F03 | `robustness_experiment` | `robustness_results.csv` | `beta<1`; `capacity_violation`, `excess_alert_rate` | seeds 42–51; c_fn ∈ {1, 10, 100} |
| F03 | `reserve_experiment` | `reserve_summary.csv` | scenario `A`, reserve 0 | β ∈ {0.1, 0.2, 0.4} |
| F10 | `extended_robustness_experiment` | `extended_robustness_results.csv` | scenario `D`, `budget_violation` (mean over seeds) | p=0.05, β=0.1, B ∈ {500, 1000, 2000, 4000} |
| F10 | `budget_experiment` | `budget_summary.csv` | seed 42, p=0.05, `budget_violation=1` | as above |
| F11 | `reserve_experiment` | `reserve_summary.csv`; `reserve_results.csv` | scenarios A and B; `mean_additional_cost` | δ ∈ {0…0.02}; ρ ∈ {0…0.2} |
| F12 | `uncertainty_experiment` | `uncertainty_summary.csv` | per metric and policy | 9 scenarios: p ∈ {0.01, 0.05, 0.1}, c_fn ∈ {5, 10, 20} |

## Cost units
- F03 (robustness) uses absolute split-size costs.
- F10, F11 (budget and reserve scenario B) use absolute horizon-N costs (N = 16,467).
- F12 (uncertainty) uses absolute horizon-N costs.
Keep these conventions separate when comparing numbers across findings.

## Notes
- Selection is validation-only; test columns are evaluation only.
- Uncertainty summaries average per-seed statistics across 10 seeds. Recompute from `uncertainty_results.csv` (720 rows) when checking.
