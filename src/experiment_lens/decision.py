"""Turn experiment evidence into an auditable release decision."""

import pandas as pd

from experiment_lens.cuped import run_cuped_analysis, treatment_mask
from experiment_lens.schemas import ABOptions, ABResult, DecisionResult, Metric, MetricResult, Verdict
from experiment_lens.stats_core import analyze_ab_test, apply_bh_fdr, check_srm


def run_experiment(frame: pd.DataFrame, spec: ABOptions) -> DecisionResult:
    """Gate outcome analysis on SRM, then check primary and guardrail evidence."""
    mask = treatment_mask(frame, spec.variant_col, spec.control, spec.treatment)
    treated = int(mask.sum())
    srm = check_srm([len(mask) - treated, treated],
                    [1 - spec.expected_treatment_share, spec.expected_treatment_share])
    if srm.flagged:
        return DecisionResult(verdict=Verdict.INVALID_SRM, srm=srm,
                              rationale="Traffic allocation differs from plan. Investigate assignment before reading lift.")

    configured = [*spec.secondary, *spec.guardrails]
    columns = [metric.column for metric in [spec.primary, *configured]]
    if len(set(columns)) != len(columns) or spec.variant_col in columns:
        raise ValueError("Choose distinct outcome metrics separate from the variant column")

    def test(metric: Metric) -> ABResult:
        if metric.column not in frame:
            raise ValueError(f"Outcome column is missing: {metric.column}")
        values = frame[metric.column]
        return analyze_ab_test(values[~mask], values[mask], metric.kind, spec.alpha)

    cuped = None
    if spec.covariate_col:
        cuped = run_cuped_analysis(frame, spec.primary.column, spec.covariate_col, spec.variant_col,
                                   control=spec.control, treatment=spec.treatment, kind=spec.primary.kind,
                                   alpha=spec.alpha)
        primary, evidence = cuped.raw, cuped.adjusted
    else:
        primary = evidence = test(spec.primary)

    estimates = [test(metric) for metric in configured]
    q_values, rejected = apply_bh_fdr([result.p_value for result in estimates], spec.alpha)
    metrics = []
    for index, (metric, result, q, significant) in enumerate(zip(configured, estimates, q_values, rejected, strict=True)):
        role = "secondary" if index < len(spec.secondary) else "guardrail"
        signed_lift = result.lift if metric.higher_is_better else -result.lift
        metrics.append(MetricResult(metric=metric, role=role, estimate=result, adjusted_p_value=q,
                                    degraded=role == "guardrail" and signed_lift < 0 and significant))

    harms = [metric.metric.column for metric in metrics if metric.degraded]
    low, high = evidence.ci_low, evidence.ci_high
    if not spec.primary.higher_is_better:
        low, high = -high, -low
    significant = evidence.p_value <= spec.alpha
    if harms:
        verdict, rationale = Verdict.ROLLBACK, f"Guardrail degradation after multiple-testing correction ({', '.join(harms)})."
    elif significant and high < 0:
        verdict, rationale = Verdict.ROLLBACK, "The primary metric moved reliably in the harmful direction."
    elif significant and low > 0:
        verdict, rationale = Verdict.SHIP, "The primary metric improved and the configured checks detected no guardrail degradation."
    else:
        verdict, rationale = Verdict.HOLD, "The primary metric has no clear directional effect at the chosen threshold."
    return DecisionResult(verdict=verdict, rationale=rationale, srm=srm,
                          primary=primary, cuped=cuped, metrics=metrics)
