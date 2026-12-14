import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from experiment_lens.datasets import PRESETS, load_preset, regional_policy_did
from experiment_lens.schemas import (
    ABRequest, DecisionResult, DiDRequest, PowerRequest, SequentialRequest,
    SRMRequest, Verdict,
)


@pytest.mark.parametrize("name", PRESETS)
def test_presets_are_deterministic_and_fresh(name):
    first = load_preset(name)
    second = load_preset(name)
    pd.testing.assert_frame_equal(first, second)
    assert first is not second
    assert not first.isna().any().any()


def test_checkout_has_balanced_traffic_and_lift():
    frame = load_preset("checkout_conversion_win")
    assert frame["variant"].value_counts().to_dict() == {"control": 5000, "treatment": 5000}
    means = frame.groupby("variant")[["converted", "revenue"]].mean()
    assert (means.loc["treatment"] > means.loc["control"]).all()
    assert frame["revenue"].corr(frame["pre_spend"]) > 0.65


def test_broken_randomization_creates_apparent_lift():
    frame = load_preset("broken_randomization_srm")
    assert frame["variant"].value_counts().to_dict() == {"treatment": 10600, "control": 9400}
    means = frame.groupby("variant")["converted"].mean()
    assert means["treatment"] > means["control"]


def test_peeking_path_has_one_naive_crossing():
    frame = load_preset("peeking_false_alarm")
    z = frame["increment"].cumsum() / np.sqrt(frame["information"])
    assert list(frame.loc[np.abs(z) > 1.96, "day"]) == [4]


def test_panel_contains_two_groups_and_a_common_launch():
    frame = regional_policy_did()
    assert not frame.duplicated(["unit", "period"]).any()
    assert set(frame.treated) == {0, 1}
    assert frame["post"].eq(frame["period"].ge(0)).all()


def test_schema_round_trip_and_defaults():
    power = PowerRequest(kind="binary", baseline=0.2, mde=0.02)
    assert PowerRequest.model_validate_json(power.model_dump_json()) == power
    assert ABRequest(rows=[{"x": 1, "variant": "control"}], primary={"column": "x"}).alpha == 0.05
    assert SequentialRequest(increments=[0.2], information=[1]).max_information is None
    assert DiDRequest(rows=[{"outcome": 1}]).unit_col == "unit"
    decision = DecisionResult(verdict="HOLD", rationale="Uncertain", srm={
        "statistic": 0, "p_value": 1, "flagged": False, "expected_counts": [5, 5],
    })
    assert decision.verdict is Verdict.HOLD


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValidationError):
        PowerRequest(kind="binary", baseline=0.2, mde=0)
    with pytest.raises(ValidationError):
        SRMRequest(observed_counts=[12.0, 8], expected_ratios=[1, 1])
    with pytest.raises(ValidationError):
        SequentialRequest(increments=[float("nan")], information=[1])
    with pytest.raises(ValueError, match="Unknown preset"):
        load_preset("missing")
