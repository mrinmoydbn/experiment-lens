# Build log

## 1. Scaffold, schemas, and four presets

Added the project configuration, requirements, package skeleton, `schemas.py`, `datasets.py`, the preset index, README, and dataset/schema tests. The examples show a real checkout lift, apparent lift from broken allocation, a day-4 false alarm under repeated checking, and a regional rollout with a known effect. All 10 tests passed. They check deterministic generation, exact allocations, the day-4 crossing, panel structure, and validation for invalid counts, nonfinite inputs, and unknown presets.

## 2. Fixed-horizon inference and power planning

Added `stats_core.py` and its tests. The engine checks traffic proportions, estimates sample sizes, compares experiment arms, and adjusts p-values across metrics. All 19 tests passed. At 20,000 assignments, 50/50 was clean and 52/48 gave a chi-square statistic of 32 and p < 0.001. Across 400 null runs per metric type, binary false positives were 22/400 (5.50%) and continuous false positives were 21/400 (5.25%). Tests also checked power against normal calculations, Welch inference and BH adjustment against SciPy, and handled zero events, zero baselines, invalid counts, and infeasible rates. The binary comparison uses a pooled z test and a Newcombe interval.

## 3. CUPED and sequential monitoring

Added `cuped.py`, `sequential.py`, and their tests. CUPED uses the pooled relationship between past activity and current outcomes. On a fixture with correlation 0.699, adjustment reduced the standard error by 29.54% and estimated a lift of 0.3634 for a true lift of 0.35. A missing, invalid, or constant covariate falls back to the unadjusted result with a warning. The sequential test sets boundaries from the probability of first crossing under the null. In 300 five-look runs, the naive method falsely stopped 47 times (15.67%) and the O'Brien-Fleming design stopped 12 times (4.00%). All 26 tests passed, including an independent two-look integration and the day-4 false alarm example.

## 4. Difference-in-differences

Added `causal.py` and its tests. The analysis compares the treated and control groups before and after their shared launch, checks whether those groups already had different slopes, and shows the effect by period relative to the last pre-period. All 30 tests passed. The fitted effect was +3.4617 for a true +3.5 (p = 7.37e-37). The diagnostic detected the deliberately divergent slopes, and the event study matched the directly calculated period gaps. Tests also covered too few clusters, a single pre-period, invalid cohort timing, and incomplete or duplicate panels. The fallback reports HC3 with an explicit warning about within-unit dependence.

## 5. Verdicts, SQLite, and the API

Added `decision.py`, `storage.py`, `api.py`, audit schemas, and API/decision tests. A traffic allocation failure stops the readout before outcomes are read. Otherwise the chosen primary estimate drives the decision, and a guardrail with statistically significant harm after BH correction triggers a rollback. The API saves successful analysis summaries, including blocked SRM readouts, in SQLite. All 38 tests passed, covering every route, persistence across app instances, verdict direction, guardrail overrides, pagination, malformed inputs, and missing presets. The installed Starlette version emitted one deprecation warning for its HTTPX-based test client.

## 6. Streamlit workbench and final verification

Added `ui.py` and Streamlit smoke tests, and finished the README with launch commands, dataset formats, and statistical assumptions. The four tabs cover sample planning, A/B and CUPED readouts, repeated looks, and the regional rollout. The UI handles invalid inputs and missing uploads without interrupting the other tabs. The direct mode needs one process, and optional API mode records analysis results in the SQLite history. A fresh full suite passed 41 tests with zero failures. Editable installation and dependency checks passed. Both servers returned HTTP 200 on loopback. The only pytest warning came from Starlette deprecating its HTTPX TestClient integration.
