"""Difference-in-differences for a balanced two-cohort, common-launch panel."""

from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from statsmodels.regression.linear_model import OLS

from experiment_lens.schemas import DiDResult, EventPoint
from experiment_lens.stats_core import estimate_t, vector


def run_did_analysis(
    panel_df: pd.DataFrame, unit_col: str = "unit", time_col: str = "period",
    treated_col: str = "treated", post_col: str = "post", outcome_col: str = "outcome",
) -> DiDResult:
    """Estimate the treated-by-post effect, pre-period slope, and event study."""
    columns = [unit_col, time_col, treated_col, post_col, outcome_col]
    if (len(set(columns)) != len(columns) or not panel_df.columns.is_unique
            or not set(columns).issubset(panel_df.columns) or panel_df.empty):
        raise ValueError("The panel needs distinct unit, period, treated, post, and outcome columns")
    units, time_index, treatment, post_indicator, measure = (panel_df[col] for col in columns)
    groups, identifiers = pd.factorize(units)
    period = vector(time_index, "Period")
    treated = vector(treatment, "Treated indicator")
    post = vector(post_indicator, "Post indicator")
    y = vector(measure, "Outcome")
    if (groups < 0).any() or not np.isin(treated, [0, 1]).all() or not np.isin(post, [0, 1]).all():
        raise ValueError("Unit IDs must be present and treated/post indicators must be 0 or 1")
    design_keys = pd.DataFrame({"unit": groups, "period": period, "treated": treated})
    periods = np.unique(period)
    cluster_count = len(identifiers)
    if design_keys.duplicated(["unit", "period"]).any() or len(period) != cluster_count * len(periods):
        raise ValueError("Use a balanced panel with exactly one row per unit and period")
    by_unit = design_keys.groupby("unit")["treated"]
    if (by_unit.nunique() > 1).any():
        raise ValueError("Treatment-group membership must be constant within each unit")
    counts = by_unit.first().value_counts()
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError("The panel needs at least two units in each cohort")
    pre = post == 0
    if not pre.any() or pre.all() or period[pre].max() >= period[~pre].min():
        raise ValueError("All cohorts must use the same launch, with pre-periods strictly before post-periods")

    warnings = []
    covariance: Literal["cluster", "HC3"] = "cluster"
    if cluster_count < 20 or counts.min() < 5:
        covariance = "HC3"
        warnings.append(
            "Few independent units are available. HC3 fallback does not account for within-unit dependence."
        )

    def fit(features: NDArray, rows: slice | NDArray) -> tuple[NDArray, NDArray, float]:
        design = np.column_stack((np.ones(len(features)), features))
        model = OLS(y[rows], design)
        if covariance == "cluster":
            fitted = model.fit(cov_type="cluster", cov_kwds={"groups": groups[rows]}, use_t=True)
            df = cluster_count - 1.0
        else:
            fitted = model.fit(cov_type="HC3", use_t=True)
            df = fitted.df_resid
        return fitted.params, fitted.bse, df

    all_rows = slice(None)
    coefficients, errors, df = fit(np.column_stack((treated, post, treated * post)), all_rows)
    effect = estimate_t(float(coefficients[-1]), float(errors[-1]), df, 0.05)

    reference = float(period[pre].max())
    pretrend = None
    if period[pre].min() < reference:
        trend = period[pre] - reference
        span = float(-trend.min())
        if not np.isfinite(span):
            raise ValueError("The pre-period time span exceeds numeric range")
        trend /= span
        pre_treated = treated[pre]
        coef, se, dof = fit(np.column_stack((pre_treated, trend, trend * pre_treated)), pre)
        pretrend = estimate_t(float(coef[-1]) / span, float(se[-1]) / span, dof, 0.05)
    else:
        warnings.append("At least two pre-periods are needed to estimate a pre-trend.")

    pretrend_flagged = pretrend is not None and pretrend.p_value <= 0.05
    if pretrend_flagged:
        warnings.append("The pre-period slopes differ. Treat the DiD estimate as descriptive.")
    event_periods = periods[periods != reference]
    period_dummies = (period[:, None] == event_periods).astype(float)
    features = np.column_stack((treated, period_dummies, period_dummies * treated[:, None]))
    coef, se, dof = fit(features, all_rows)
    estimates = [
        EventPoint(period=float(event_period), **estimate_t(float(value), float(error), dof, 0.05).model_dump())
        for event_period, value, error in zip(
            event_periods, coef[-len(event_periods):], se[-len(event_periods):], strict=True
        )
    ]
    return DiDResult(effect=effect, pretrend=pretrend, pretrend_flagged=pretrend_flagged,
                     event_study=estimates, reference_period=reference,
                     covariance=covariance, warnings=warnings)
