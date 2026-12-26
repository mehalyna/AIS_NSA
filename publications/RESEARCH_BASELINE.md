# Research Baseline

Frozen reference for the NSA_MM economic-evaluation study. Numbers below were read from the result CSVs and the environment at the time of writing. Nothing here was rerun.

## Repository state
- Git HEAD: `3d2180c` (`Add uncertainty experiment module and tests`, author `mehalyna`).
- Working tree was clean at the audit. The new modules, tests and results were committed by the repository owner, not by the assistant. Compiled `.pyc` files are tracked in HEAD and should be removed from version control.

## Dataset
- File: `UNSW_NB15.csv` (repository root).
- SHA-256: `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559`.
- 82,332 rows, 45 columns, UTF-8 with BOM (read with `utf-8-sig`).

## Environment
- Python 3.12.10.
- numpy 2.5.5, pandas 3.1.1, scikit-learn 1.10.0, pytest 9.2.0.
- Windows 11, PowerShell and Git Bash.

## Split, features and labels
- Stratified 60/20/20 split with `random_state` set to the experiment seed (42 for the core runs, 42–51 for robustness runs).
- Train 49,399 (normal 22,200; attack 27,199). Validation 16,466 (normal 7,400; attack 9,066). Test 16,467 (normal 7,400; attack 9,067).
- Features: 39 numeric columns. Excluded: `id`, `attack_cat`, `label` (target), and the non-numeric `proto`, `service`, `state`.
- Label semantics: `0` = normal, `1` = attack. False positive = normal flagged as attack; false negative = attack missed.
- The StandardScaler is fit on normal training rows only, then applied to all splits.

## Core detector
- `DistanceDetector` with metric `euclidean` or `mahalanobis` (LedoitWolf precision on normal training data).
- Detector centers are drawn without replacement from normal training rows with a seeded RNG.
- Anomaly score = minimum distance to any center. Prediction rule: attack if score > radius.
- Detector counts m = 50, 100, 200, 500.

## Audit outcome
- Read-only audit of the new modules, tests and CSVs: **PASS with 3 WARN and 1 FAIL**.
- FAIL: version control, as described above.
- 225 new unit tests pass in a single combined run (16 test files; legacy `test_fuzzy_threat.py` excluded).
- Cross-experiment consistency at seed 42 holds: robustness vs constrained (12/12), reserve zero vs constrained (6/6) and budget (4/4), extended robustness vs extended (2/2).

## Known limitations and warnings
1. **Mixed cost units.** Absolute totals (economic, constrained, budget, reserve, uncertainty, robustness) are not directly comparable to per-sample costs (extended, prevalence, break-even, extended robustness). See the cost conventions below.
2. **Baseline dependency.** `economic_experiment` reads `results/baseline_results.csv`; it becomes stale if the dataset or split changes.
3. **Finding labels.** The F-identifiers used in the publication plan (F01–F12) are not defined anywhere in the repository. Their definitions are taken from the study brief and should be confirmed by the author.
4. **Small seed count.** Multi-seed results use 10 seeds. Reported SDs and frequencies are descriptive; no statistical significance is claimed.
5. **Capacity violations on test.** Optimized thresholds often sit at the capacity boundary, so small validation-to-test shifts produce violations (154 of 360 robustness rows).
6. **Undefined ROSI.** Always-normal has zero security cost, so ROSI is undefined and recorded as NaN.
7. **Code clarity.** The uncertainty aggregator has a convoluted diff-column loop. Its results were checked and are consistent.

## Cost conventions

| Convention | Modules | Definition |
|---|---|---|
| Absolute, split-size | economic, constrained, sensitivity, extended (cost totals), economic_experiment | Total cost over the split. Validation n = 16,466; test n = 16,467. |
| Absolute, horizon N | budget, reserve (B), uncertainty, robustness (budget-related) | Expected total over N = 16,467: `N·(c_fp(1−p)FPR + c_fn·p(1−TPR) + c_tp·p·TPR) + c_detector·m` |
| Per-sample | extended (normalized), prevalence, break-even, extended robustness | Classification cost per sample of the split, plus `c_detector·m / N` for operating cost |

Operating cost is charged once per evaluation (not per sample). Normalization requires care when comparing across conventions: multiply per-sample values by N to compare with absolute totals.
