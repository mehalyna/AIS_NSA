# Paper 2 — Findings (concise)

F-identifiers follow the study brief; the repository does not define them. Values are from `NSA_MM/results/` CSVs. Derived values are marked.

## F03 — Capacity violation risk
- **Claim.** Validation-optimized thresholds frequently exceed the alert-capacity limit on test data, most often at tight β.
- **Evidence (`robustness_results.csv`, 10 seeds × 3 c_fn; 300 rows with β<1).** 154 of 300 rows violate (51%). Per (metric, β) out of 30 cells: euclidean β=0.1 → 21, 0.2 → 27, 0.4 → 12, 0.6 → 8, 0.8 → 10; mahalanobis 0.1 → 18, 0.2 → 24, 0.4 → 14, 0.6 → 10, 0.8 → 10. No violations at β=1.0.
- **Evidence (`reserve_summary.csv`, scenario A, zero reserve, 10 seeds).** Violation frequency at β=0.1: 0.7 (euclidean), 0.6 (mahalanobis); at β=0.4: 0.4 and 0.5.
- **Evidence (`reserve_summary.csv`, zero reserve).** Maximum alert-rate excess over the limit ranges from 0.0034 to 0.0145 (0.34–1.45 pp) across β and metric.
- **Source.** `robustness_experiment`; `reserve_experiment`.
- **Limits.** Frequencies over 10 seeds; excesses are small in absolute terms.

## F10 — Budget violation risk
- **Claim.** Security-cost violations on test occur at low budgets and disappear at larger ones.
- **Evidence (`extended_robustness_results.csv`, scenario D, p=0.05, β=0.1, 10 seeds; violation frequency).** Euclidean: B=500 → 0.2, B=1,000 → 0.3, B≥2,000 → 0.0. Mahalanobis: 0.4, 0.1, 0.0.
- **Evidence (`budget_summary.csv`, seed 42, p=0.05).** At B=500 the selected configuration's security cost exceeds the budget on test: euclidean 528.3, mahalanobis 508.7.
- **Source.** `budget_experiment`; `budget_summary.csv`; `extended_robustness_experiment`.
- **Limits.** One prevalence and one β. Frequencies over 10 seeds.

## F11 — Economic cost of safety reserves
- **Claim.** Reserves remove the measured violations at a modest economic cost.
- **Evidence (`reserve_summary.csv`, scenario A, β=0.1, reserve δ=0.005).** Violation frequency falls from 0.7 to 0.0 (euclidean) and 0.6 to 0.0 (mahalanobis). Mean additional cost 824.0 (euclidean) and 849.0 (mahalanobis), about 1.1% of mean test cost 74,090.7 (derived).
- **Evidence (`reserve_summary.csv`, scenario B, B=500, budget reserve ρ=0.1).** Violation frequency 0.2 → 0.0 (euclidean), mean additional cost 75.4. Mahalanobis 0.4 → 0.0, additional cost 125.1.
- **Source.** `reserve_experiment`; `reserve_results.csv`; `reserve_summary.csv`.
- **Limits.** Additional cost is paired against zero reserve on the same seed. Reserve levels tested: δ ∈ {0.0025, 0.005, 0.01, 0.02}; ρ ∈ {0.025, 0.05, 0.1, 0.2}.

## F12 — Optimality–robustness trade-off
- **Claim.** Robust policies avoid violations and reduce worst-case cost in some comparisons, but cost more on average than the nominal policy.
- **Evidence (`uncertainty_summary.csv`, 10 seeds, 9 scenarios).** Minimax regret: mean cost +151.3 (euclidean) and +134.8 (mahalanobis) relative to nominal; violation frequency 0.0. Mean-cost policy: worst-case cost −124.2 and −38.3 relative to nominal; mean-cost difference +3.4 and +1.5.
- **Evidence (reference).** Oracle mean cost 7,000.2 (euclidean) and 6,876.7 (mahalanobis). Nominal policy mean regret 300.0 and 258.1.
- **Source.** `uncertainty_experiment`; `uncertainty_results.csv`; `uncertainty_summary.csv`.
- **Limits.** Nine equally weighted scenarios; no probabilities are claimed. Regret is relative to the validation-selected oracle; 16 of 720 result rows have negative test regret (policy beat the oracle on test), so regret is not a bound.
