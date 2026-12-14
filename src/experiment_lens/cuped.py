"""Pre-experiment adjustment using one pooled CUPED coefficient."""

import numpy as np
import pandas as pd

from experiment_lens.schemas import CUPEDResult, Estimate, MetricKind
from experiment_lens.stats_core import analyze_ab_test, vector


def treatment_mask(df: pd.DataFrame, variant_col: str, control: str, treatment: str) -> np.ndarray:
    if not df.columns.is_unique or variant_col not in df:
        raise ValueError("Provide a table with unique column names and a variant column")
    labels = df[variant_col]
    if control == treatment or not labels.isin([control, treatment]).all():
        raise ValueError("Variant values must match the two distinct configured arm labels")
    return labels.eq(treatment).to_numpy(dtype=bool)


def run_cuped_analysis(
    df: pd.DataFrame, metric_col: str, covariate_col: str, variant_col: str = "variant",
    *, control: str = "control", treatment: str = "treatment",
    kind: MetricKind = "continuous", alpha: float = 0.05,
) -> CUPEDResult:
    """Estimate theta without arm labels, then compare adjusted arm means."""
    mask = treatment_mask(df, variant_col, control, treatment)
    if metric_col not in df:
        raise ValueError(f"Outcome column is missing: {metric_col}")
    if covariate_col in {metric_col, variant_col}:
        raise ValueError("Use a separate pre-experiment covariate column")
    outcome = vector(df[metric_col], "Outcome")
    raw = analyze_ab_test(outcome[~mask], outcome[mask], kind, alpha)

    def unadjusted(warning: str) -> CUPEDResult:
        return CUPEDResult(raw=raw, adjusted=Estimate.model_validate(raw.model_dump(include=set(Estimate.model_fields))),
                           theta=None, variance_reduction_pct=0, sample_size_multiplier=1, warning=warning)

    if covariate_col not in df:
        return unadjusted("Pre-experiment covariate column is missing. Showing the unadjusted result.")
    try:
        covariate = vector(df[covariate_col], "Covariate")
    except ValueError:
        return unadjusted("The covariate contains missing or nonnumeric values. Showing the unadjusted result.")

    centered = covariate - covariate.mean()
    variance_sum = float(centered @ centered)
    if not np.isfinite(variance_sum) or variance_sum == 0 or raw.standard_error == 0:
        return unadjusted("The covariate or raw metric has no usable variation. Showing the unadjusted result.")
    theta = float(centered @ (outcome - outcome.mean()) / variance_sum)
    adjusted_values = outcome - theta * centered
    fitted = analyze_ab_test(adjusted_values[~mask], adjusted_values[mask], "continuous", alpha)
    estimate = Estimate.model_validate(fitted.model_dump(include=set(Estimate.model_fields)))
    ratio = (estimate.standard_error / raw.standard_error) ** 2
    return CUPEDResult(raw=raw, adjusted=estimate, theta=theta,
                       variance_reduction_pct=100 * (1 - ratio),
                       sample_size_multiplier=1 / ratio if ratio else None)
