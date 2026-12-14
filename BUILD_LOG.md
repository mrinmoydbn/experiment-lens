# Build log

## 1. Scaffold, schemas, and four presets

Added the project configuration, requirements, package skeleton, `schemas.py`, `datasets.py`, the preset index, README, and dataset/schema tests. The examples show a real checkout lift, apparent lift from broken allocation, a day-4 false alarm under repeated checking, and a regional rollout with a known effect. All 10 tests passed. They check deterministic generation, exact allocations, the day-4 crossing, panel structure, and validation for invalid counts, nonfinite inputs, and unknown presets.

## 2. Fixed-horizon inference and power planning

Added `stats_core.py` and its tests. The engine checks traffic proportions, estimates sample sizes, compares experiment arms, and adjusts p-values across metrics. All 19 tests passed. At 20,000 assignments, 50/50 was clean and 52/48 gave a chi-square statistic of 32 and p < 0.001. Across 400 null runs per metric type, binary false positives were 22/400 (5.50%) and continuous false positives were 21/400 (5.25%). Tests also checked power against normal calculations, Welch inference and BH adjustment against SciPy, and handled zero events, zero baselines, invalid counts, and infeasible rates. The binary comparison uses a pooled z test and a Newcombe interval.
