# Failure modes and guardrail boundaries

Each case was reproduced locally with synthetic rows or a built-in preset.

## 1. Small allocation imbalances can pass the SRM gate

- **Scenario / input pattern.** Plan a 50/50 split. Supply 14 `control` rows and 6 `treatment` rows, with outcomes alternating between 0 and 1 in each arm. For a smaller case, supply 2 rows per arm.
- **Observed behavior.** The 14/6 sample passed the sample-ratio mismatch (SRM) gate and returned a lift estimate and `HOLD`. The 2/2 sample raised a validation error before outcome analysis.
- **Root cause.** [`stats_core.py`](src/experiment_lens/stats_core.py) `check_srm` applies a Pearson chi-square test at the configured threshold, with a minimum expected count per arm. [`decision.py`](src/experiment_lens/decision.py) `run_experiment` gates on its flag.
- **Current guardrail / mitigation.** A flagged mismatch returns `INVALID_SRM` before lift analysis. Treat an early pass as limited evidence, and check assignment logs when counts look suspicious.
- **Production upgrade path.** Add exact tests for sparse counts, planned minimum exposure for automated decisions, and continuous allocation monitoring by routing cohort.

## 2. An inconclusive guardrail can still yield SHIP

- **Scenario / input pattern.** Supply 20 rows per arm. Set the primary outcome to 0 through 19 in control and 10 through 29 in treatment. Set the cost guardrail to 0 through 19 in control and 1 through 20 in treatment, with lower cost preferred.
- **Observed behavior.** The cost estimate moved in the harmful direction, but the guardrail returned `degraded=false` and the overall verdict was `SHIP`.
- **Root cause.** [`decision.py`](src/experiment_lens/decision.py) `run_experiment` requires an adverse effect and rejection after Benjamini–Hochberg correction to mark a guardrail as degraded.
- **Current guardrail / mitigation.** Detected degradation overrides a primary win. Review adverse estimates and their intervals before acting on the verdict.
- **Production upgrade path.** Give critical guardrails prespecified non-inferiority margins and require enough evidence to clear them before automated rollout.

## 3. A single missing covariate disables CUPED for the readout

- **Scenario / input pattern.** Load `checkout_conversion_win` and replace the first `pre_spend` value with `NaN`. Analyze `revenue` using `pre_spend` as the covariate.
- **Observed behavior.** The result warned about the unusable covariate, returned no fitted coefficient, and used the raw standard error for the adjusted result.
- **Root cause.** [`cuped.py`](src/experiment_lens/cuped.py) `run_cuped_analysis` falls back as soon as [`stats_core.py`](src/experiment_lens/stats_core.py) `vector` rejects a missing or non-finite covariate value.
- **Current guardrail / mitigation.** The fallback preserves all observations and makes the loss of adjustment visible.
- **Production upgrade path.** Audit covariate coverage by arm and use a prespecified, validated missing-data strategy with adjustment coverage reported alongside the result.

## 4. Omitting the planned maximum changes interim stopping

- **Scenario / input pattern.** Submit score increments `[0, 0, 0, 4.2]` at cumulative information `[1, 2, 3, 4]` for a design planned to reach information 5. Compare omitting the maximum with passing `max_information=5`.
- **Observed behavior.** Omitting the maximum signaled a sequential stop at look 4. Supplying the planned maximum yielded no stop.
- **Root cause.** [`sequential.py`](src/experiment_lens/sequential.py) `run_sequential_analysis` uses the last supplied information value as the maximum when the optional argument is omitted.
- **Current guardrail / mitigation.** The function rejects a maximum below the latest look. Pass the same prespecified maximum in every partial readout.
- **Production upgrade path.** Persist the monitoring plan at experiment creation and derive every look from its versioned maximum and spending settings.

## 5. Near-duplicate information times can halt sequential analysis

- **Scenario / input pattern.** Submit increments `[0, 0]` at cumulative information `[9999, 10000]`.
- **Observed behavior.** Analysis raises a `ValueError` saying the information fractions are too closely spaced for reliable boundary integration.
- **Root cause.** [`sequential.py`](src/experiment_lens/sequential.py) `_boundaries` checks the smallest relative step between active looks against the quadrature resolution limit.
- **Current guardrail / mitigation.** The solver stops with a numerical diagnostic. Prespecify valid spacing before data collection.
- **Production upgrade path.** Validate look schedules before activation and calibrate an adaptive solver against independent calculations before supporting denser schedules.

## 6. A small DiD panel yields a weaker uncertainty estimate

- **Scenario / input pattern.** Restrict `regional_policy_did` to synthetic units `0, 1, 32, 33` and periods `-1, 0, 1`.
- **Observed behavior.** The fit returned `HC3` covariance and warnings about within-unit dependence and insufficient pre-periods. It returned `pretrend=None` and `pretrend_flagged=false`.
- **Root cause.** [`causal.py`](src/experiment_lens/causal.py) `run_did_analysis` switches covariance methods when there are too few units or units per cohort. The pre-trend fit requires at least two pre-periods.
- **Current guardrail / mitigation.** Inspect the covariance label and whether a pre-trend estimate is available before interpreting the effect or the flag.
- **Production upgrade path.** Add design-aware minimums for causal reporting and evaluate small-cluster inference with simulation and a validated wild cluster bootstrap where appropriate.

## 7. A staggered rollout fails DiD validation

- **Scenario / input pattern.** In `regional_policy_did`, set `post=0` for all treated rows at period 0 while control rows keep period 0 marked as post.
- **Observed behavior.** The fit raises a `ValueError` requiring a common launch. It returns no effect estimate.
- **Root cause.** [`causal.py`](src/experiment_lens/causal.py) `run_did_analysis` requires the latest pre-period to precede the earliest post-period across the panel.
- **Current guardrail / mitigation.** Validation rejects data that violate the common-launch design before regression.
- **Production upgrade path.** Model adoption time explicitly and add cohort-by-time effects with a prespecified comparison group and design-specific inference.
