import numpy as np
import pandas as pd
import pytest

from experiment_lens.causal import run_did_analysis
from experiment_lens.datasets import regional_policy_did


def test_known_lift_with_parallel_pretrends():
    panel = regional_policy_did()
    result = run_did_analysis(panel)
    print(f"DiD lift={result.effect.lift:.4f}, p={result.effect.p_value:.3g}")
    assert result.effect.lift == pytest.approx(3.5, abs=0.5)
    assert result.effect.p_value < 0.01
    assert result.covariance == "cluster"
    assert result.pretrend is not None
    assert not result.pretrend_flagged
    assert result.reference_period == -1
    means = panel.groupby(["period", "treated"])["outcome"].mean().unstack()
    gaps = means[1] - means[0]
    for event in result.event_study:
        assert event.lift == pytest.approx(gaps.loc[event.period] - gaps.loc[-1])
        assert event.ci_low <= event.lift <= event.ci_high


def test_diverging_pretrend_is_flagged():
    result = run_did_analysis(regional_policy_did(violated=True))
    assert result.pretrend_flagged
    assert result.pretrend is not None
    assert result.pretrend.lift == pytest.approx(1.15, abs=0.15)
    assert result.pretrend.p_value < 0.01
    assert any("descriptive" in message for message in result.warnings)


def test_few_clusters_and_single_pre_period():
    panel = regional_policy_did()
    subset = panel[panel.unit.isin([0, 1, 32, 33]) & panel.period.isin([-1, 0, 1])]
    result = run_did_analysis(subset.sample(frac=1, random_state=2))
    assert result.covariance == "HC3"
    assert result.pretrend is None and not result.pretrend_flagged
    assert any("within-unit" in message for message in result.warnings)
    assert np.isfinite(result.effect.standard_error)


def test_panel_validation():
    panel = regional_policy_did()
    with pytest.raises(ValueError, match="balanced"):
        run_did_analysis(panel.iloc[1:])
    with pytest.raises(ValueError, match="balanced"):
        run_did_analysis(pd.concat([panel, panel.iloc[:1]]))
    switching = panel.copy()
    switching.loc[0, "treated"] = 1
    with pytest.raises(ValueError, match="membership"):
        run_did_analysis(switching)
    late_launch = panel.copy()
    late_launch.loc[(late_launch.period == 0) & (late_launch.treated == 1), "post"] = 0
    with pytest.raises(ValueError, match="same launch"):
        run_did_analysis(late_launch)
