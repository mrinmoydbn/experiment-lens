import numpy as np
import pytest
from scipy.stats import false_discovery_control, norm, ttest_ind

from experiment_lens.stats_core import analyze_ab_test, apply_bh_fdr, check_srm, plan_sample_size


def test_srm_balanced_and_skewed_at_20000():
    clean = check_srm([10000, 10000], [0.5, 0.5])
    skew = check_srm([10400, 9600], [1, 1])
    assert not clean.flagged and clean.p_value == 1
    assert skew.flagged and skew.p_value < 0.001
    assert skew.statistic == pytest.approx(32)


def test_srm_unequal_assignment_and_invalid_inputs():
    assert not check_srm([4000, 6000], [2, 3]).flagged
    for counts, ratios in [([2, 3], [1, 1]), ([5, 5.5], [1, 1]), ([8, 8], [1, 0]), ([20, 10], [1])]:
        with pytest.raises(ValueError):
            check_srm(counts, ratios)


@pytest.mark.parametrize("kind,seed", [("binary", 630), ("continuous", 280)])
def test_aa_false_positive_calibration(kind, seed):
    rng = np.random.default_rng(seed)
    draws = rng.binomial(1, 0.2, size=(400, 2, 800)) if kind == "binary" else (
        rng.lognormal(0.1, 0.8, size=(400, 2, 800))
    )
    false_positives = sum(analyze_ab_test(a, b, kind).p_value < 0.05 for a, b in draws)
    rate = false_positives / len(draws)
    print(f"{kind} A/A: {false_positives}/400 ({rate:.2%})")
    assert 0.025 <= rate <= 0.08


def test_continuous_power_and_sensitivity():
    result = plan_sample_size("continuous", 10, 0.2, sd=1)
    approximation = 2 * ((norm.isf(0.025) + norm.ppf(0.8)) / 0.2) ** 2
    assert result.control_n == result.treatment_n == int(np.ceil(approximation))
    assert all(a.control_n >= b.control_n for a, b in zip(result.curve, result.curve[1:]))
    unequal = plan_sample_size("continuous", 10, 0.2, sd=1, allocation=2)
    assert abs(unequal.treatment_n - 2 * unequal.control_n) <= 2


def test_binary_power_and_infeasible_alternative():
    result = plan_sample_size("binary", 0.2, 0.02)
    critical = norm.isf(0.025) * np.sqrt(2 * 0.21 * 0.79 / result.control_n)
    alternative_se = np.sqrt((0.2 * 0.8 + 0.22 * 0.78) / result.control_n)
    assert norm.sf((critical - 0.02) / alternative_se) + norm.cdf((-critical - 0.02) / alternative_se) >= 0.8
    with pytest.raises(ValueError, match="between zero and one"):
        plan_sample_size("binary", 0.98, 0.03)


def test_welch_matches_scipy_and_reports_relative_lift():
    control, treatment = [1, 2, 2, 4], [2, 3, 5, 7, 10]
    actual = analyze_ab_test(control, treatment)
    reference = ttest_ind(treatment, control, equal_var=False)
    assert actual.p_value == pytest.approx(reference.pvalue)
    assert [actual.ci_low, actual.ci_high] == pytest.approx(reference.confidence_interval())
    assert actual.relative_lift == pytest.approx(actual.lift / np.mean(control))


def test_pooled_binary_z_and_zero_event_arms():
    estimate = analyze_ab_test([1] * 20 + [0] * 80, [1] * 35 + [0] * 65, "binary")
    assert estimate.lift == pytest.approx(0.15)
    assert estimate.p_value == pytest.approx(2 * norm.sf(0.15 / np.sqrt(0.275 * 0.725 * 0.02)))
    zero = analyze_ab_test([0] * 20, [0] * 20, "binary")
    assert zero.relative_lift is None
    assert zero.p_value == 1 and zero.ci_low < 0 < zero.ci_high
    with pytest.raises(ValueError, match="Binary outcomes"):
        analyze_ab_test([1, 0], [1, 2], "binary")


def test_bh_fdr_exactness_and_monotonicity():
    values = np.array([0.9, 0.002, 0.01, 0.06, 0.002, 0.3, 0, 1, 0.049])
    adjusted, reject = apply_bh_fdr(values, alpha=0.04)
    assert adjusted == pytest.approx(false_discovery_control(values))
    assert np.all(np.diff(np.array(adjusted)[np.argsort(values)]) >= 0)
    assert reject == [value <= 0.04 for value in adjusted]
    assert apply_bh_fdr([]) == ([], [])
    with pytest.raises(ValueError):
        apply_bh_fdr([1.1])
