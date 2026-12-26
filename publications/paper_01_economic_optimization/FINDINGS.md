# Paper 1 — Findings

Each entry gives the claim, the numbers, the source module and CSV, the parameters, and the limits of the evidence. Values are read from the CSVs in `NSA_MM/results/`. "Derived" marks values computed from CSV columns.

F-identifiers are the publication labels from the study brief. The repository does not define them; the titles below follow the brief.

---

## R1 — Economic versus technical optimization, cost-ratio sensitivity, metric ranking

### F01 — Economic optimization beats the F1-optimal technical threshold
- **Claim.** Choosing the radius by validation cost reduces test cost relative to the validation-F1-optimal radius.
- **Evidence (single split, seed 42, c_fn=10, c_fp=1; `economic_results.csv`).** Test savings vs F1 baseline (%): euclidean 32.9 (m=50), 69.3 (m=100), 70.1 (m=200), 51.5 (m=500); mahalanobis 74.2, 70.3, 69.9, 59.2.
- **Evidence (10 seeds, β=1, c_fn=10; `robustness_summary.csv`).** Mean economic test cost 7,090.8 (euclidean) and 7,144.0 (mahalanobis). Mean savings vs F1 17,961.6 and 18,038.0 (absolute units). Derived F1 mean cost ≈ 25,052 and 25,182.
- **Evidence (`tables/T02_economic_optimization.csv`, β=1, 10 seeds; per-seed relative savings vs F1, mean (SD)).** Euclidean: c_fn=1 → 2.6 (2.5), positive in 9/10 seeds; c_fn=10 → 71.6 (1.9), 10/10; c_fn=100 → 96.9 (0.3), 10/10. Mahalanobis: 1.4 (1.6), 8/10; 71.5 (1.7), 10/10; 96.9 (0.2), 10/10. Savings rise with c_fn in 10/10 seeds for both metrics. Versus the best trivial strategy the savings are 44.8 / 4.2 / 2.3 % (euclidean) and 47.2 / 3.5 / 2.2 % (mahalanobis).
- **Parameters.** c_fp=1, c_fn=10, c_tp=0, c_detector=0, β=1.0 (uncapped).
- **Limits.** The F1 baseline ignores costs by design. Single-split figures are not averages. No significance test was run.

### F01.1 — Cost-ratio sensitivity
- **Claim.** Savings relative to the F1 baseline depend on the cost ratio c_fn/c_fp. The cost-optimal detector count was m=200 at every tested ratio.
- **Evidence (`sensitivity_summary.csv`, m=200 in all 16 rows).** Savings vs baseline (%), euclidean / mahalanobis: ratio 0.5 → 17.2 / 21.4; 1 → 3.5 / 7.1; 2 → 0.0 / 0.0; 5 → 46.0 / 46.4; 10 → 70.1 / 69.9; 25 → 87.0 / 86.8; 50 → 93.3 / 93.1; 100 → 96.6 / 96.5.
- **Source.** `sensitivity_experiment`; `sensitivity_summary.csv` (full grid in `sensitivity_results.csv`).
- **Parameters.** c_fp=1; c_fn ∈ {0.5, 1, 2, 5, 10, 25, 50, 100}; both metrics; m ∈ {50, 100, 200, 500}; seed 42.
- **Limits.** Ratio 2 gives zero savings: on this split the F1 radius coincides with the cost-optimal radius. Single split.

### F05 — Metric ranking depends on the cost ratio
- **Claim.** Neither metric dominates across cost ratios; the ranking changes with the ratio, and margins at high ratios are small.
- **Evidence (`sensitivity_summary.csv`).** Mahalanobis has higher savings at ratios 0.5, 1 and 5 (by 4.2, 3.7 and 0.4 pp). Euclidean is higher at ratios 10, 25, 50 and 100, by at most 0.2 pp.
- **Evidence (`robustness_results.csv`, 10 seeds, β=1).** At c_fn=1, euclidean cost exceeds mahalanobis in 10/10 seeds (mean difference +176.9). At c_fn=10, euclidean is cheaper in 7 of 10 seeds (mean difference −53.2). At c_fn=100, euclidean is cheaper in 7, more expensive in 2, tied in 1 (mean difference −6.8).
- **Source.** `sensitivity_experiment`; `robustness_experiment`.
- **Limits.** The c_fn=10 mean difference is small relative to the cost scale (about 7,000). Only four detector counts are tested.

---

## R2 — Diminishing marginal returns, optimal detector scale

### F02 — Marginal savings from capacity decline
- **Claim.** Extra alert capacity yields decreasing marginal cost savings. At c_fn=10 the marginal savings fall across all four consecutive intervals in every one of the 10 seeds, for both metrics.
- **Evidence (`tables/T03a_marginal_returns.csv`, c_fn=10, paired per seed, cost units per percentage point of β; mean (SD)).** Euclidean: 1,472.0 (106.8), 1,215.3 (60.1), 642.0 (92.9), 438.5 (43.7), 318.1 (19.2) for β intervals 0.1–0.2, 0.2–0.4, 0.4–0.6, 0.6–0.8, 0.8–1.0. Mahalanobis: 1,472.1 (87.4), 1,257.6 (62.0), 623.6 (80.6), 419.1 (29.0), 311.5 (16.1). Strictly decreasing across all four intervals: 10/10 seeds for each metric.
- **Source.** `robustness_experiment`, `robustness_results.csv` (`econ_test_cost`); computed by `build_tables.py` (`build_t03a`).
- **Parameters.** c_fp=1, c_fn=10, β ∈ {0.1, 0.2, 0.4, 0.6, 0.8, 1.0}, seeds 42–51.
- **Limits.** Interval values are 10-seed means. The decline is descriptive; no curve was fitted. Correction: the earlier draft reported only euclidean values as derived from means of costs; the values above are paired per-seed marginals and both metrics are now reported.

### F04 — Detector count at the cost optimum
- **Claim (corrected).** The cost-optimal detector scale depends on operating costs. Adding a per-detector cost (c_detector=10 relative to 0) reduces the selected detector count in 7 of 10 seeds for both metrics (scenario A, capacity β=0.1). Recall falls in 6 of 10 seeds, so the reduction is not free in detection quality.
- **Separate single-split observation (not a general claim).** At c_fn=10 and c_detector=0 on seed 42, the validation-selected detector count is m=200 for both metrics, and m=200 also has the lowest test cost. Neither extreme of the grid (m=50, m=500) is optimal here. This does not transfer to other seeds or cost settings.
- **Evidence (`economic_results.csv`; validation cost, the selection criterion).** Euclidean: m=50 → 7,161; 100 → 7,200; 200 → 6,917; 500 → 7,106. Mahalanobis: 50 → 7,193; 100 → 7,286; 200 → 6,900; 500 → 7,144. Lowest validation cost at m=200 for both metrics.
- **Evidence (`economic_results.csv`; test cost, reported for evaluation).** Euclidean: 7,200; 7,192; 6,975; 7,198. Mahalanobis: 7,362; 7,288; 6,955; 7,229. Lowest at m=200 for both metrics.
- **Evidence (`sensitivity_summary.csv`).** m=200 is the validation-selected count in all 16 (ratio, metric) rows.
- **Evidence (`tables/T03b_detector_scale.csv`, scenario A, seeds 42–51, c_detector 0 → 10).** Detector-count reduction in 7/10 seeds for euclidean and 7/10 for mahalanobis. Test recall change (c_detector 10 minus 0): mean −0.0026 (euclidean) and −0.0031 (mahalanobis); recall fell in 6/10 seeds for both metrics.
- **Source.** `economic_experiment`; `sensitivity_experiment`; `extended_robustness_experiment` (scenario A); summarized in `tables/` via `build_tables.py`.
- **Limits.** The grid has four values, so "optimal" means best within this grid. Single split; the 10-seed robustness runs do not test m. Differences between neighbouring m values were not tested across seeds.

---

## R3 — Nonmonotonic prevalence–efficiency relationship

### F06 — Relative savings peak at intermediate prevalence
- **Claim.** Relative savings against the best trivial strategy are negative at very low prevalence, peak near p=0.1, and decline at higher prevalence.
- **Evidence (`extended_robustness_results.csv`, scenario B, β=0.1, 10 seeds; mean relative savings %, euclidean / mahalanobis).** p=0.001 → −136.7 / −138.4; 0.01 → 3.6 / 4.1; 0.05 → 25.9 / 27.8; 0.1 → 33.1 / 34.3; 0.25 → 26.9 / 27.4; 0.55 → 16.2 / 16.2.
- **Evidence (`tables/T04_prevalence.csv`, same scenario; SD in parentheses).** Euclidean: −136.7 (1.8), 3.6 (0.8), 25.9 (3.6), 33.1 (3.2), 26.9 (1.7), 16.2 (0.5). Mahalanobis: −138.4 (1.8), 4.1 (0.5), 27.8 (3.8), 34.3 (2.5), 27.4 (1.4), 16.2 (0.5).
- **Evidence (scenario `B_max`; `tables/T04_prevalence.csv`).** The maximum-savings prevalence is 0.1 for all 10 seeds under both metrics.
- **Evidence (`prevalence_results.csv`, seed 42).** Same ordering on the single split.
- **Source.** `prevalence_experiment`; `extended_robustness_experiment`.
- **Parameters.** c_fp=1, c_fn=10, c_tp=1, c_detector=5, N=16,467.
- **Limits.** The peak location depends on these costs. The negative value at p=0.001 coincides with the fixed operating term c_detector·m/N ≈ 0.015 per sample for m=50; no causal attribution was tested.

---

## R4 — Break-even prevalence

### F07 — Break-even prevalence
- **Claim.** Under these costs, a detector beats always-normal only above a break-even prevalence near 0.008, and each seed has one crossing.
- **Evidence (`extended_robustness_results.csv`, scenario C, 10 seeds; validation midpoints).** Euclidean mean 0.00827 (SD 0.00037; range 0.00765–0.00895). Mahalanobis mean 0.00806 (SD 0.00042; range 0.00745–0.00885). Test midpoints: euclidean 0.00828 (SD 0.00037); mahalanobis 0.00802 (SD 0.00022). Every seed has exactly one validation and one test crossing.
- **Evidence (seed 42, `break_even_results.csv`).** Validation sign-change interval [0.0081, 0.0082] (euclidean, m=50); test interval [0.0084, 0.0085].
- **Source.** `break_even_experiment`; `break_even_results.csv`; `extended_robustness_experiment`.
- **Parameters.** As F06, β=0.1, prevalence grid 0.0005–0.02 (step 0.0001).
- **Limits.** Grid resolution is 0.0001; midpoints are descriptive.

### F07.1 — Theoretical lower bound
- **Claim.** Positive savings require p > (c_detector·m_min/N)/(c_fn − c_tp). For these costs with m_min=50 the bound is 0.001687.
- **Evidence.** `break_even_results.csv` column `theoretical_lower_bound` = 0.001687. No row with positive validation savings has p ≤ 0.001687; the smallest prevalence with positive validation savings is 0.0081 (1,005 such rows).
- **Source.** `break_even_experiment`.
- **Limits.** The bound is a necessary condition from the model; the empirical check covers this grid only.

### F07.2 — Empirical gap to the bound
- **Claim.** The observed break-even is roughly 4.8–4.9 times the theoretical bound.
- **Evidence (derived from F07 means ÷ 0.001687).** Validation: euclidean 4.90, mahalanobis 4.78. Test: euclidean 4.91, mahalanobis 4.75.
- **Evidence (`tables/T05_break_even.csv`, per-seed ratio midpoint ÷ bound, mean (SD; range)).** Euclidean validation 4.90 (0.22; 4.54–5.31); mahalanobis validation 4.78 (0.25; 4.42–5.25). Euclidean test midpoint mean 0.00828, mahalanobis 0.00802 (ranges in T05).
- **Limits.** Specific to these costs (c_fn=10, c_tp=1, c_detector=5). Ratio of descriptive means across 10 seeds; no interval estimate is claimed.

### F07.3 — Capacity does not change the break-even sign
- **Claim (qualified).** On this grid, the sign of validation savings is the same for β = 0.1, 0.4 and 1.0 at every prevalence point. Capacity does not bind in the break-even window, so this is consistent with the capacity constraint being inactive there. It does not show that capacity is irrelevant in a binding regime.
- **Evidence (`tables/T05_break_even.csv`, seed 42, validation-selected rows).** Sign identical across β at 196/196 prevalence points for euclidean and 196/196 for mahalanobis. In the window 0.0075–0.009 (16 grid points × 3 β), the maximum expected test alert rate is 0.00434 (euclidean) and 0.00365 (mahalanobis), against an alert limit of 0.1; 0 capacity violations in 48 rows. At p=0.0005 and m=50, savings are identical across β (−0.014382).
- **Source.** `break_even_experiment`; `break_even_results.csv`; `build_tables.py` (`build_t05_f073`).
- **Limits.** Single split (seed 42), not 10 seeds. Checked only at β ∈ {0.1, 0.4, 1.0} and only where capacity is slack. Capacity constraints can bind elsewhere (see Paper 2, F03).

---

## R5 — Net benefit versus ROSI; budget saturation

### F08 — Net benefit rises and ROSI falls as budget grows
- **Claim.** Increasing the security budget raises net benefit but lowers ROSI, because added security spend grows faster than the gain.
- **Evidence (seed 42, `budget_summary.csv`, p=0.05, β=0.1, euclidean).** Budget 500 → net benefit 1,430.4, ROSI 270.7; 1,000 → 1,436.8, 269.2; 2,000 → 2,024.4, 140.6; 4,000 → 2,110.8, 99.1.
- **Evidence (10 seeds, scenario D, `extended_robustness_results.csv`, euclidean mean ROSI).** B=500 → 294.0; 1,000 → 203.9; 2,000 → 129.3; 4,000 → 117.6.
- **Source.** `budget_experiment`; `budget_summary.csv`; `extended_robustness_experiment`.
- **Parameters.** c_fp=1, c_fn=10, c_tp=1, c_detector=5, p=0.05, β=0.1, N=16,467.
- **Limits.** ROSI is undefined when security cost is zero (always-normal) and is excluded from means. Budget 500 is a violating configuration on test (see Paper 2, F10).

### F09 — Budget saturation
- **Claim (qualified).** Average net benefit rises only slightly from B=2,000 to B=4,000 in the 10-seed run. The configuration is unchanged for most seeds, but not all, so "saturation" holds on average, not for every seed.
- **Evidence (`tables/T06_budget_rosi.csv`, scenario D, paired by seed, B=4,000 minus B=2,000).** Euclidean: mean gain 21.9 (SD 46.7, about 1.0% of 2,112.6); 3 of 10 seeds show a positive gain; 7 of 10 seeds select the same configuration (detector count and radius). Mahalanobis: 10 of 10 seeds identical; gain 0.
- **Evidence (`tables/T06_budget_rosi.csv`, means over 10 seeds).** Euclidean net benefit: 2,112.6 (B=2,000) and 2,134.5 (B=4,000). Mahalanobis: 2,292.6 at both.
- **Source.** `extended_robustness_experiment`; `build_tables.py` (`build_t06`).
- **Limits.** One prevalence (0.05) and one β (0.1). On seed 42 alone (`budget_summary.csv`) the gain from 2,000 to 4,000 is about 4% (2,024.4 → 2,110.8), so the size of the post-2,000 gain depends on the seed.
