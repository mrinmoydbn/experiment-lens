"""Typed inputs and outputs shared by the workbench and HTTP API."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt

Probability = Annotated[FiniteFloat, Field(gt=0, lt=1)]
Positive = Annotated[FiniteFloat, Field(gt=0)]
MetricKind = Literal["binary", "continuous"]
Cell = str | StrictInt | FiniteFloat | bool | None
Row = dict[str, Cell]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PowerRequest(Model):
    kind: MetricKind
    baseline: FiniteFloat
    mde: Positive
    sd: Positive | None = None
    alpha: Probability = 0.05
    power: Probability = 0.8
    allocation: Positive = 1.0


class PowerPoint(Model):
    mde: float
    control_n: int
    treatment_n: int


class PowerResult(PowerPoint):
    curve: list[PowerPoint]


class SRMRequest(Model):
    observed_counts: list[Annotated[int, Field(ge=0, strict=True)]] = Field(min_length=2)
    expected_ratios: list[Positive] = Field(min_length=2)
    alpha: Probability = 0.001


class SRMResult(Model):
    statistic: float
    p_value: float
    flagged: bool
    expected_counts: list[float]


class Estimate(Model):
    lift: float
    ci_low: float
    ci_high: float
    standard_error: float
    p_value: float


class ABResult(Estimate):
    control_mean: float
    treatment_mean: float
    relative_lift: float | None
    control_n: int
    treatment_n: int


class CUPEDResult(Model):
    raw: ABResult
    adjusted: Estimate
    theta: float | None
    variance_reduction_pct: float
    sample_size_multiplier: float | None
    warning: str | None = None


class Metric(Model):
    column: str = Field(min_length=1)
    kind: MetricKind = "continuous"
    higher_is_better: bool = True


class ABOptions(Model):
    primary: Metric
    secondary: list[Metric] = Field(default_factory=list)
    guardrails: list[Metric] = Field(default_factory=list)
    covariate_col: str | None = None
    variant_col: str = "variant"
    control: str = "control"
    treatment: str = "treatment"
    expected_treatment_share: Probability = 0.5
    alpha: Probability = 0.05


class ABRequest(ABOptions):
    rows: list[Row] = Field(min_length=1)


class SequentialRequest(Model):
    increments: list[FiniteFloat] = Field(min_length=1)
    information: list[Positive] = Field(min_length=1)
    max_information: Positive | None = None
    alpha: Probability = 0.05


class SequentialLook(Model):
    look: int
    information_fraction: float
    z: float
    boundary: float | None
    alpha_spent: float
    naive_significant: bool
    sequential_significant: bool


class SequentialResult(Model):
    looks: list[SequentialLook]
    naive_stop: int | None
    sequential_stop: int | None
    diagnosis: str


class DiDRequest(Model):
    rows: list[Row] = Field(min_length=1)
    unit_col: str = "unit"
    time_col: str = "period"
    treated_col: str = "treated"
    post_col: str = "post"
    outcome_col: str = "outcome"


class EventPoint(Estimate):
    period: float


class DiDResult(Model):
    effect: Estimate
    pretrend: Estimate | None
    pretrend_flagged: bool
    event_study: list[EventPoint]
    reference_period: float
    covariance: Literal["cluster", "HC3"]
    warnings: list[str]


class Verdict(StrEnum):
    SHIP = "SHIP"
    HOLD = "HOLD"
    ROLLBACK = "ROLLBACK"
    INVALID_SRM = "INVALID_SRM"


class MetricResult(Model):
    metric: Metric
    role: Literal["secondary", "guardrail"]
    estimate: ABResult
    adjusted_p_value: float
    degraded: bool


class DecisionResult(Model):
    verdict: Verdict
    rationale: str
    srm: SRMResult
    primary: ABResult | None = None
    cuped: CUPEDResult | None = None
    metrics: list[MetricResult] = Field(default_factory=list)


AuditKind = Literal["ab", "sequential", "did"]
AuditResult = DecisionResult | SequentialResult | DiDResult


class AuditRecord(Model):
    id: int
    created_at: datetime
    kind: AuditKind
    result: AuditResult
