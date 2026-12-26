# Paper 1 — Findings

Each entry gives the claim, the numbers, the source module and CSV, the parameters, and the limits of the evidence. Values are read from the CSVs in `NSA_MM/results/`. "Derived" marks values computed from CSV columns.

F-identifiers are the publication labels from the study brief. The repository does not define them; the titles below follow the brief.

---

## R1 — Economic versus technical optimization, cost-ratio sensitivity, metric ranking

### F01 — Economic optimization beats the F1-optimal technical threshold
- **Claim.** Choosing the radius by validation cost reduces test cost relative to the validation-F1-optimal radius.
- **Evidence (single split, seed 42, c_fn=10, c_fp=1; `economic_results.csv`).** Test savings vs F1 baseline (%): euclidean 32.9 (m=50), 69.3 (m=100), 70.1 (m=200), 51.5 (m=500); mahalanobis 74.2, 70.3, 69.9, 59.2.
- **Evidence (10 seeds, β=1, c_fn=10; `robustness_summary.csv`).** Mean economic test cost 7,090.8 (euclidean) and 7,144.0 (mahalanobis). Mean savings vs F1 17,961.6 and 18,038.0 (absolute units). Derived F1 mean cost ≈ 25,052 and 25,182.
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
- **Claim.** Extra alert capacity yields decreasing marginal cost savings. For euclidean at c_fn=10, the decline is strict in each of the 10 seeds.
- **Evidence (`robustness_results.csv`, euclidean, c_fn=10; means across seeds).** Mean economic test cost by β: 0.1 → 74,090.7; 0.2 → 59,371.1; 0.4 → 35,065.1; 0.6 → 22,224.4; 0.8 → 13,453.7; 1.0 → 7,090.8. Derived marginal savings per percentage point of β: 1,472.0 (0.1→0.2), 1,215.3 (0.2→0.4), 642.0 (0.4→0.6), 438.5 (0.6→0.8), 318.1 (0.8→1.0).
- **Source.** `robustness_experiment`, `robustness_results.csv`; marginals derived from the mean costs above. Mahalanobis marginals were not computed.
- **Parameters.** c_fp=1, c_fn=10, β ∈ {0.1, 0.2, 0.4, 0.6, 0.8, 1.0}, seeds 42–51.
- **Limits.** Slopes come from means across 10 seeds; decline is a descriptive pattern, not a fitted curve.

### F04 — Detector count at the cost optimum
- **Claim.** On the single split at c_fn=10, the lowest economic test cost occurs at m=200 for both metrics, not at the largest or smallest count.
- **Evidence (`economic_results.csv`, test cost).** Euclidean: m=50 → 7,200; 100 → 7,192; 200 → 6,975; 500 → 7,198. Mahalanobis: 50 → 7,362; 100 → 7,288; 200 → 6,955; 500 → 7,229.
- **Evidence (`sensitivity_summary.csv`).** m=200 is the selected count in all 16 (ratio, metric) rows.
- **Source.** `economic_experiment`; `sensitivity_experiment`.
- **Limits.** The grid has four values, so "optimal" means best within this grid. Differences between neighbouring m values were not tested across seeds. Single split for the economic table.

---

## R3 — Nonmonotonic prevalence–efficiency relationship

### F06 — Relative savings peak at intermediate prevalence
- **Claim.** Relative savings against the best trivial strategy are negative at very low prevalence, peak near p=0.1, and decline at higher prevalence.
- **Evidence (`extended_robustness_results.csv`, scenario B, β=0.1, 10 seeds; mean relative savings %, euclidean / mahalanobis).** p=0.001 → −136.7 / −138.4; 0.01 → 3.6 / 4.1; 0.05 → 25.9 / 27.8; 0.1 → 33.1 / 34.3; 0.25 → 26.9 / 27.4; 0.55 → 16.2 / 16.2.
- **Evidence (scenario `B_max`).** The maximum-savings prevalence is 0.1 for all 10 seeds under both metrics.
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
- **Limits.** Specific to these costs (c_fn=10, c_tp=1, c_detector=5). Ratio of descriptive means.

### F07.3 — Capacity does not change the break-even sign
- **Claim.** Near the break-even region, the sign of validation savings is the same for β = 0.1, 0.4 and 1.0.
- **Evidence.** `break_even_results.csv` contains 196 selected rows per (metric, β) for β ∈ {0.1, 0.4, 1.0}. The validation-savings sign agrees across β at every prevalence checked; at p=0.0005 and m=50, savings are identical across β (−0.014382).
- **Source.** `break_even_experiment`; `break_even_results.csv`.
- **Limits.** Checked on this grid and cost setting only. Capacity constraints can bind elsewhere (see Paper 2, F03).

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
- **Claim.** Net benefit gains little beyond a budget of 2,000 in the 10-seed run.
- **Evidence (`extended_robustness_results.csv`, scenario D, mean net benefit).** Euclidean: 2,112.6 (B=2,000) → 2,134.5 (B=4,000), a gain of 1.0%. Mahalanobis: 2,292.6 at both budgets.
- **Source.** `extended_robustness_experiment`.
- **Limits.** Reported for one prevalence (0.05) and one β (0.1). On seed 42 alone the gain from 2,000 to 4,000 is larger (about 4%), so saturation depends on the seed set.
