"""Fixed-horizon tests, sample-size planning, and false discovery control."""

from math import ceil, isfinite, sqrt
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.stats import chi2, norm, t
from statsmodels.stats.proportion import confint_proportions_2indep

from experiment_lens.schemas import ABResult, Estimate, MetricKind, PowerPoint, PowerRequest, PowerResult, SRMResult


def check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1 or alpha / 2 == 0:
        raise ValueError("alpha must be between zero and one and representable in both tails")


def vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a one-dimensional array of finite values")
    return result


def check_srm(observed_counts: ArrayLike, expected_ratios: ArrayLike, alpha: float = 0.001) -> SRMResult:
    """Pearson goodness-of-fit test against planned allocation weights."""
    check_alpha(alpha)
    counts = np.asarray(observed_counts, dtype=object)
    ratios = vector(expected_ratios, "Expected ratios")
    if counts.ndim != 1 or len(counts) < 2 or len(counts) != len(ratios):
        raise ValueError("Supply matching observed counts and ratios for at least two arms")
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 0 for n in counts):
        raise ValueError("Observed counts must be nonnegative integers")
    if (ratios <= 0).any():
        raise ValueError("Expected ratios must be positive")
    observed = vector(counts, "Observed counts")
    weights = ratios / ratios.max()
    expected = observed.sum() * (weights / weights.sum())
    if not np.isfinite(expected).all() or (expected < 5).any():
        raise ValueError("The chi-square SRM check requires at least five expected observations per arm")
    residuals = (observed - expected) / np.sqrt(expected)
    statistic = float(residuals @ residuals)
    p_value = float(chi2.sf(statistic, len(observed) - 1))
    return SRMResult(statistic=statistic, p_value=p_value, flagged=p_value <= alpha,
                     expected_counts=expected.tolist())


def plan_sample_size(
    kind: MetricKind, baseline: float, mde: float, sd: float | None = None,
    alpha: float = 0.05, power: float = 0.8, allocation: float = 1.0,
) -> PowerResult:
    """Estimate required per-arm counts for an absolute positive effect."""
    spec = PowerRequest(kind=kind, baseline=baseline, mde=mde, sd=sd,
                        alpha=alpha, power=power, allocation=allocation)
    check_alpha(spec.alpha)
    if power <= alpha:
        raise ValueError("Target power must exceed alpha")
    if kind == "binary" and not 0 < baseline < baseline + mde < 1:
        raise ValueError("Binary baseline and baseline plus MDE must lie between zero and one")
    if kind == "continuous" and sd is None:
        raise ValueError("Continuous planning requires a common outcome standard deviation")
    cutoff = norm.isf(alpha / 2)

    def size(effect: float) -> PowerPoint:
        if kind == "binary":
            alternative = baseline + effect
            pooled = (baseline + allocation * alternative) / (1 + allocation)
            null_sd = sqrt(pooled * (1 - pooled) * (1 + 1 / allocation))
            alt_sd = sqrt(baseline * (1 - baseline) + alternative * (1 - alternative) / allocation)
        else:
            assert sd is not None
            null_sd = alt_sd = sd * sqrt(1 + 1 / allocation)
        critical = cutoff * null_sd / alt_sd

        def power_error(signal: float) -> float:
            return float(norm.sf(critical - signal) + norm.sf(critical + signal) - power)

        if not isfinite(critical):
            raise ValueError("Planning settings exceed numeric range")
        upper = critical + norm.isf((1 - power) / 2)
        signal = brentq(power_error, 0, upper) if power_error(0) < 0 else 0.0
        control = (signal * alt_sd / effect) ** 2
        return PowerPoint(mde=effect, control_n=max(2, ceil(control)),
                          treatment_n=max(2, ceil(control * allocation)))

    factors = np.linspace(0.5, 2.0, 13)
    effects = [float(mde * factor) for factor in factors
               if kind == "continuous" or baseline + mde * factor < 1]
    return PowerResult(**size(mde).model_dump(), curve=[size(effect) for effect in effects])


def estimate_t(lift: float, se: float, df: float, alpha: float) -> Estimate:
    if not isfinite(lift) or not isfinite(se) or se < 0:
        raise ValueError("Effect estimate or standard error exceeds numeric range")
    if se == 0:
        return Estimate(lift=lift, standard_error=0, ci_low=lift, ci_high=lift,
                        p_value=1.0 if lift == 0 else 0.0)
    margin = float(t.isf(alpha / 2, df)) * se
    return Estimate(lift=lift, standard_error=se, ci_low=lift - margin, ci_high=lift + margin,
                    p_value=float(2 * t.sf(abs(lift) / se, df)))


def analyze_ab_test(
    control: ArrayLike, treatment: ArrayLike, kind: MetricKind = "continuous", alpha: float = 0.05,
) -> ABResult:
    """Compare independent observations using a pooled z test or Welch's t test."""
    check_alpha(alpha)
    left, right = vector(control, "Control"), vector(treatment, "Treatment")
    n_left, n_right = len(left), len(right)
    if min(n_left, n_right) < 2:
        raise ValueError("Each arm needs at least two observations")
    mean_left, mean_right = float(left.mean()), float(right.mean())
    lift = mean_right - mean_left
    if kind == "binary":
        if not np.isin(left, [0, 1]).all() or not np.isin(right, [0, 1]).all():
            raise ValueError("Binary outcomes must be 0 or 1")
        successes_left, successes_right = int(left.sum()), int(right.sum())
        pooled = (successes_left + successes_right) / (n_left + n_right)
        null_se = sqrt(pooled * (1 - pooled) * (1 / n_left + 1 / n_right))
        se = sqrt(mean_left * (1 - mean_left) / n_left + mean_right * (1 - mean_right) / n_right)
        p_value = float(2 * norm.sf(abs(lift) / null_se)) if null_se else 1.0
        low, high = confint_proportions_2indep(successes_right, n_right, successes_left, n_left,
                                               method="newcomb", alpha=alpha)
        estimate = Estimate(lift=lift, standard_error=se, ci_low=low, ci_high=high, p_value=p_value)
    elif kind == "continuous":
        v_left, v_right = float(left.var(ddof=1) / n_left), float(right.var(ddof=1) / n_right)
        se = sqrt(v_left + v_right)
        df = n_left + n_right - 2.0
        if se and isfinite(se):
            weight = v_left / (v_left + v_right)
            df = 1 / (weight**2 / (n_left - 1) + (1 - weight)**2 / (n_right - 1))
        estimate = estimate_t(lift, se, df, alpha)
    else:
        raise ValueError("Metric kind must be binary or continuous")
    relative_lift = lift / mean_left if mean_left else None
    if relative_lift is not None and not isfinite(relative_lift):
        relative_lift = None
    return ABResult(**estimate.model_dump(), control_mean=mean_left, treatment_mean=mean_right,
                    relative_lift=relative_lift, control_n=n_left, treatment_n=n_right)


def apply_bh_fdr(p_values: ArrayLike, alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Return BH-adjusted p-values and rejection flags in input order."""
    check_alpha(alpha)
    values = vector(p_values, "p-values")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return adjusted.tolist(), (adjusted <= alpha).tolist()
