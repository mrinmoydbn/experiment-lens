"""Streamlit workbench, with direct Python services by default."""

import os
import sys
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import TypeVar

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

# Streamlit Community Cloud installs requirements.txt and runs this source file.
if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_lens.causal import run_did_analysis
from experiment_lens.datasets import load_preset, regional_policy_did
from experiment_lens.decision import run_experiment
from experiment_lens.schemas import ABOptions, DecisionResult, DiDResult, Metric, Model, PowerResult, SequentialResult, Verdict
from experiment_lens.sequential import run_sequential_analysis
from experiment_lens.stats_core import plan_sample_size

TEAL = "#008A80"
INDIGO = "#6659CC"
ORANGE = "#D16A22"
SLATE = "#70839B"
AB_EXAMPLES = {
    "Checkout conversion win": "checkout_conversion_win",
    "Broken randomization": "broken_randomization_srm",
}

Result = TypeVar("Result", bound=Model)


def read_csv(contents: bytes) -> pd.DataFrame:
    """Read a CSV with one record per observation."""
    frame = pd.read_csv(BytesIO(contents), encoding="utf-8-sig")
    if frame.empty or len(frame.columns) < 2:
        raise ValueError("Upload a CSV with headers, at least two columns, and at least one data row")
    return frame


def _rows(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def _run(
    route: str, result_type: type[Result], local: Callable[[], Result], payload: Callable[[], dict],
) -> Result:
    endpoint = os.environ.get("EXPERIMENT_LENS_API_URL", "").strip().rstrip("/")
    if not endpoint:
        return local()
    request_data = payload()
    cached = st.session_state.get(route)
    if cached is not None and cached[:2] == (endpoint, request_data):
        return cached[2]
    response = httpx.post(endpoint + route, json=request_data, timeout=30)
    if response.is_error:
        raise ValueError(f"API returned {response.status_code}: {response.json().get('detail', 'Request failed')}")
    result = result_type.model_validate(response.json())
    st.session_state[route] = (endpoint, request_data, result)
    return result


def _chart(fig: go.Figure, key: str, height: int = 320) -> None:
    fig.update_layout(height=height, margin=dict(l=12, r=16, t=16, b=12),
                      legend=dict(orientation="h", y=-0.28), hovermode="closest")
    st.plotly_chart(fig, key=key, config={"displaylogo": False, "displayModeBar": False})


def power_tab() -> None:
    controls, chart = st.columns([1, 2], gap="large")
    with controls:
        kind = st.radio("Metric type", ["binary", "continuous"], horizontal=True,
                        format_func={"binary": "Conversion rate", "continuous": "Continuous"}.__getitem__)
        if kind == "binary":
            baseline_pct = st.slider("Baseline conversion (%)", 1, 95, 20)
            minimum_pp = st.slider("Minimum detectable lift (percentage points)", 0.5,
                                   float(min(20, 99 - baseline_pct)), 2.0, step=0.5)
            baseline, mde, sd = baseline_pct / 100, minimum_pp / 100, None
        else:
            baseline = st.number_input("Baseline mean", value=100.0)
            mde = st.number_input("Minimum detectable lift", min_value=0.01, value=5.0)
            sd = st.number_input("Outcome standard deviation", min_value=0.01, value=25.0)
        target = st.slider("Target power (%)", 50, 99, 80)
        allocation = st.slider("Treatment per control assignment", 0.25, 4.0, 1.0, step=0.25)
        alpha = st.number_input("Significance level", 0.001, 0.2, 0.05, step=0.005, format="%.3f",
                                key="power_alpha")
    spec = dict(kind=kind, baseline=baseline, mde=mde, sd=sd, power=target / 100,
                allocation=allocation, alpha=alpha)
    result = _run("/power", PowerResult, lambda: plan_sample_size(**spec), lambda: spec)
    with chart:
        left, middle, right = st.columns(3)
        left.metric("Control", f"{result.control_n:,}")
        middle.metric("Treatment", f"{result.treatment_n:,}")
        right.metric("Total sample", f"{result.control_n + result.treatment_n:,}")
        scale = 100 if kind == "binary" else 1
        fig = go.Figure(go.Scatter(x=[point.mde * scale for point in result.curve],
                                  y=[point.control_n + point.treatment_n for point in result.curve],
                                  mode="lines+markers", line=dict(color=TEAL)))
        fig.add_vline(x=result.mde * scale, line_dash="dot", line_color=SLATE)
        fig.update_xaxes(title="Detectable lift (percentage points)" if kind == "binary" else "Detectable lift")
        fig.update_yaxes(title="Total observations")
        _chart(fig, "power_curve")
        st.caption("Two-sided normal-approximation plan for independent observations.")


def _metric_kind(values: pd.Series) -> str:
    observed = pd.to_numeric(values, errors="coerce")
    return "binary" if len(observed) and observed.isin([0, 1]).all() else "continuous"


def _ab_options(frame: pd.DataFrame, source: str) -> ABOptions:
    columns = frame.columns.tolist()
    variant = st.selectbox("Variant column", columns, index=columns.index("variant") if "variant" in columns else 0)
    labels = frame[variant].dropna().astype(str).unique().tolist()
    if len(labels) != 2:
        raise ValueError("The variant column must contain exactly two arm labels")
    frame[variant] = frame[variant].astype("string")
    others = [column for column in columns if column != variant]
    left, right = st.columns(2)
    control = left.selectbox("Control arm", labels, index=labels.index("control") if "control" in labels else 0)
    treatment = next(label for label in labels if label != control)
    right.caption(f"Treatment arm  ·  {treatment}")
    default = "revenue" if "revenue" in others else "converted" if "converted" in others else others[0]
    outcome = left.selectbox("Primary metric", others, index=others.index(default), key=f"{source}_outcome")
    kinds = ["binary", "continuous"]
    kind = right.selectbox("Primary metric type", kinds, index=kinds.index(_metric_kind(frame[outcome])),
                           key=f"{source}_{outcome}_kind")
    higher = left.radio("Primary improvement", ["Higher", "Lower"], horizontal=True) == "Higher"
    optional = [column for column in others if column != outcome]
    covariate = right.selectbox("Pre-experiment covariate", [None, *optional],
                               index=1 + optional.index("pre_spend") if "pre_spend" in optional else 0,
                               format_func=lambda value: value or "None")
    available = [column for column in optional if column != covariate]
    secondary = left.multiselect("Secondary metrics", available,
                                 default=["converted"] if "converted" in available and source in AB_EXAMPLES else [])
    available_guardrails = [column for column in available if column not in secondary]
    guards = right.multiselect("Guardrails", available_guardrails,
                               default=["latency_ms"] if "latency_ms" in available_guardrails and source in AB_EXAMPLES else [])
    guardrails = []
    for name in guards:
        direction = st.radio(f"{name} improvement", ["Lower", "Higher"], horizontal=True, key=f"direction_{name}")
        guardrails.append(Metric(column=name, kind=_metric_kind(frame[name]), higher_is_better=direction == "Higher"))
    share = st.slider("Planned treatment allocation (%)", 1, 99, 50)
    return ABOptions(variant_col=variant, control=control, treatment=treatment, expected_treatment_share=share / 100,
                     primary=Metric(column=outcome, kind=kind, higher_is_better=higher), covariate_col=covariate,
                     secondary=[Metric(column=name, kind=_metric_kind(frame[name])) for name in secondary],
                     guardrails=guardrails)


def _readout(result: DecisionResult, spec: ABOptions) -> None:
    srm_line = f"Sample ratio check · p = {result.srm.p_value:.3g}"
    (st.error if result.srm.flagged else st.success)(srm_line)
    notice = {Verdict.SHIP: st.success, Verdict.HOLD: st.info,
              Verdict.ROLLBACK: st.error, Verdict.INVALID_SRM: st.error}
    notice[result.verdict](f"**{result.verdict.value}** · {result.rationale}")
    if result.primary is None:
        return
    raw, cuped = result.primary, result.cuped
    estimates = {"Raw": raw}
    primary = raw
    if cuped and cuped.warning:
        st.warning(cuped.warning)
    elif cuped:
        primary = cuped.adjusted
        estimates["CUPED"] = primary
    scale = 100 if spec.primary.kind == "binary" else 1
    label = " percentage points" if scale == 100 else ""
    left, middle, right = st.columns(3)
    left.metric("Primary lift", f"{primary.lift * scale:+.3g}{' pp' if label else ''}")
    middle.metric("p-value", f"{primary.p_value:.3g}")
    if cuped and not cuped.warning:
        right.metric("Variance reduction", f"{cuped.variance_reduction_pct:.1f}%")
    fig = go.Figure()
    for (name, estimate), color in zip(estimates.items(), [SLATE, TEAL]):
        fig.add_scatter(x=[estimate.lift * scale], y=[name], mode="markers", marker=dict(size=11, color=color),
                        error_x=dict(symmetric=False, array=[(estimate.ci_high - estimate.lift) * scale],
                                     arrayminus=[(estimate.lift - estimate.ci_low) * scale], color=color),
                        showlegend=False)
    fig.add_vline(x=0, line_color=SLATE, line_dash="dot")
    fig.update_xaxes(title=f"Absolute lift{label} · 95% confidence intervals")
    _chart(fig, "ab_estimates", height=230)
    if result.metrics:
        st.dataframe([{
            "Metric": row.metric.column, "Role": row.role.title(), "Lift": round(row.estimate.lift, 6),
            "BH-adjusted p": float(f"{row.adjusted_p_value:.5g}"),
            "Guardrail status": ("Degraded" if row.degraded else "No degradation detected") if row.role == "guardrail" else "",
        } for row in result.metrics], hide_index=True)


def ab_tab() -> None:
    source = st.radio("Experiment data", [*AB_EXAMPLES, "Upload CSV"], horizontal=True, key="ab_source")
    if source in AB_EXAMPLES:
        frame = load_preset(AB_EXAMPLES[source])
    else:
        upload = st.file_uploader("Experiment CSV", type=["csv"])
        if upload is None:
            st.caption("Provide one row per randomized unit with a variant column and numeric outcomes.")
            return
        frame = read_csv(upload.getvalue())
    with st.expander("Analysis settings", expanded=source == "Upload CSV"):
        spec = _ab_options(frame, source)
    result = _run("/analyze/ab", DecisionResult, lambda: run_experiment(frame, spec),
                  lambda: {**spec.model_dump(), "rows": _rows(frame)})
    _readout(result, spec)


def sequential_tab() -> None:
    source = st.radio("Score data", ["Five-look false alarm", "Upload CSV"], horizontal=True)
    if source == "Upload CSV":
        upload = st.file_uploader("Sequential score CSV", type=["csv"], key="sequential_csv")
        if upload is None:
            st.caption("Required columns: increment and information. Rows must be in planned look order.")
            return
        frame = read_csv(upload.getvalue())
        if not {"increment", "information"}.issubset(frame.columns):
            raise ValueError("Sequential CSV needs increment and information columns")
    else:
        frame = load_preset("peeking_false_alarm")
    max_observed = float(pd.to_numeric(frame["information"], errors="raise").max())
    if not np.isfinite(max_observed) or max_observed <= 0:
        raise ValueError("Cumulative information must be positive and finite")
    left, right = st.columns(2)
    count = len(frame)
    if count > 1:
        count = left.slider("Looks observed", 1, count, count)
    maximum = right.number_input("Planned maximum information", min_value=max_observed, value=max_observed)
    spec = dict(increments=frame["increment"].iloc[:count].tolist(),
                information=frame["information"].iloc[:count].tolist(), max_information=maximum)
    result = _run("/analyze/sequential", SequentialResult, lambda: run_sequential_analysis(**spec), lambda: spec)
    (st.warning if result.naive_stop is not None and result.sequential_stop is None else st.info)(result.diagnosis)
    left, right = st.columns(2)
    left.metric("Naive first crossing", f"Look {result.naive_stop}" if result.naive_stop else "None")
    right.metric("Sequential first crossing", f"Look {result.sequential_stop}" if result.sequential_stop else "None")
    looks = [look.look for look in result.looks]
    boundary = [look.boundary for look in result.looks]
    naive = float(norm.isf(0.025))
    fig = go.Figure()
    fig.add_scatter(x=looks, y=[look.z for look in result.looks], name="Cumulative z", mode="lines+markers",
                    line=dict(color=TEAL, width=3))
    for sign in [1, -1]:
        fig.add_scatter(x=looks, y=[sign * value if value is not None else None for value in boundary],
                        name="O'Brien-Fleming", mode="lines+markers", line=dict(color=INDIGO, dash="dash"),
                        legendgroup="sequential", showlegend=sign == 1)
        fig.add_scatter(x=looks, y=[sign * naive] * len(looks), name="Naive cutoff",
                        mode="lines+markers", line=dict(color=ORANGE, dash="dot"), legendgroup="naive",
                        showlegend=sign == 1)
    fig.update_xaxes(title="Look")
    if len(looks) <= 10:
        fig.update_xaxes(tickmode="array", tickvals=looks)
    fig.update_yaxes(title="Z-score")
    _chart(fig, "sequential_path")
    st.caption(f"Cumulative false-positive budget spent through this look · {result.looks[-1].alpha_spent:.3%}")


def did_tab() -> None:
    scenario = st.radio("Regional rollout", ["Parallel pre-trends", "Diverging pre-trends"], horizontal=True)
    frame = regional_policy_did(violated=scenario == "Diverging pre-trends")
    result = _run("/analyze/did", DiDResult, lambda: run_did_analysis(frame), lambda: {"rows": _rows(frame)})
    left, middle, right = st.columns(3)
    left.metric("Estimated lift", f"{result.effect.lift:+.3f}")
    middle.metric("95% confidence interval", f"{result.effect.ci_low:+.2f} to {result.effect.ci_high:+.2f}")
    right.metric("Effect p-value", f"{result.effect.p_value:.3g}")
    for message in result.warnings:
        st.warning(message)
    if result.pretrend:
        diagnostic = "Pre-trends differ" if result.pretrend_flagged else "No pre-trend difference detected"
        st.caption(f"{diagnostic} · p = {result.pretrend.p_value:.3g} · covariance: {result.covariance}")
    launch = float(frame.loc[frame.post.eq(1), "period"].min())
    trends = go.Figure()
    for cohort, group in frame.groupby("treated"):
        averages = group.groupby("period")["outcome"].mean()
        trends.add_scatter(x=averages.index, y=averages.values, mode="lines+markers",
                           name="Treated" if cohort else "Control", line=dict(color=TEAL if cohort else INDIGO))
    trends.add_vline(x=launch, line_dash="dot", line_color=SLATE)
    trends.update_xaxes(title="Period · launch at 0")
    trends.update_yaxes(title="Mean outcome")
    events = sorted(result.event_study, key=lambda event: event.period)
    event_fig = go.Figure(go.Scatter(
        x=[event.period for event in events], y=[event.lift for event in events], mode="markers",
        marker=dict(color=TEAL, size=8), name="Period estimate",
        error_y=dict(symmetric=False, array=[event.ci_high - event.lift for event in events],
                     arrayminus=[event.lift - event.ci_low for event in events]),
    ))
    event_fig.add_scatter(x=[result.reference_period], y=[0], mode="markers", name="Reference",
                          marker=dict(color=SLATE, symbol="diamond", size=10))
    event_fig.add_vline(x=launch, line_dash="dot", line_color=SLATE)
    event_fig.add_hline(y=0, line_dash="dot", line_color=SLATE)
    event_fig.update_xaxes(title="Period")
    event_fig.update_yaxes(title="Lift relative to last pre-period")
    left, right = st.columns(2)
    with left:
        st.markdown("**Regional outcomes**")
        _chart(trends, "did_trends")
    with right:
        st.markdown("**Event study**")
        _chart(event_fig, "did_events")


def main() -> None:
    st.set_page_config(page_title="Experiment Lens", layout="wide")
    st.title("Experiment Lens")
    st.caption("Plan sample sizes, read randomized experiments, and evaluate regional rollouts.")
    tabs = st.tabs(["Power & Sample Planner", "A/B & CUPED Readout",
                    "Peeking & Sequential Monitor", "Causal DiD Lab"])
    for tab, render in zip(tabs, [power_tab, ab_tab, sequential_tab, did_tab], strict=True):
        with tab:
            try:
                render()
            except (ValueError, OverflowError, httpx.HTTPError) as exc:
                st.error(str(exc))


if __name__ == "__main__":
    main()
