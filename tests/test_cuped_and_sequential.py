import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from experiment_lens.cuped import run_cuped_analysis
from experiment_lens.datasets import load_preset
from experiment_lens.sequential import run_sequential_analysis


def test_cuped_recovers_lift_and_reduces_standard_error():
    rng = np.random.default_rng(678)
    n = 12_000
    x = rng.normal(size=n)
    treated = rng.permutation(np.repeat([False, True], n // 2))
    true_lift = 0.35
    y = 0.7 * x + np.sqrt(1 - 0.7**2) * rng.normal(size=n) + true_lift * treated
    frame = pd.DataFrame({"x": x, "y": y, "variant": np.where(treated, "treatment", "control")})
    result = run_cuped_analysis(frame, "y", "x")
    swapped = run_cuped_analysis(frame, "y", "x", control="treatment", treatment="control")
    reduction = 1 - result.adjusted.standard_error / result.raw.standard_error
    print(f"CUPED: r={np.corrcoef(x, y)[0, 1]:.3f}, SE reduction={reduction:.2%}, lift={result.adjusted.lift:.4f}")
    assert np.corrcoef(x, y)[0, 1] == pytest.approx(0.7, abs=0.04)
    assert result.theta == swapped.theta == pytest.approx(np.cov(x, y)[0, 1] / np.var(x, ddof=1))
    assert swapped.adjusted.lift == pytest.approx(-result.adjusted.lift)
    assert reduction >= 0.25
    assert result.adjusted.lift == pytest.approx(true_lift, abs=0.035)
    assert result.sample_size_multiplier == pytest.approx((1 - reduction) ** -2)


@pytest.mark.parametrize("issue", ["absent", "missing", "constant"])
def test_cuped_falls_back_without_discarding_observations(issue):
    frame = load_preset("checkout_conversion_win")
    if issue == "absent":
        frame = frame.drop(columns="pre_spend")
    elif issue == "missing":
        frame.loc[0, "pre_spend"] = np.nan
    else:
        frame["pre_spend"] = 7
    result = run_cuped_analysis(frame, "revenue", "pre_spend")
    assert result.warning and result.theta is None and result.variance_reduction_pct == 0
    assert result.raw.lift == result.adjusted.lift
    assert result.adjusted.standard_error == result.raw.standard_error


def test_sequential_null_calibration():
    rng = np.random.default_rng(2024)
    trajectories = rng.normal(size=(300, 5))
    results = [run_sequential_analysis(row, [1, 2, 3, 4, 5]) for row in trajectories]
    naive = sum(result.naive_stop is not None for result in results)
    sequential = sum(result.sequential_stop is not None for result in results)
    print(f"five-look null: naive {naive}/300 ({naive / 300:.2%}), sequential {sequential}/300 ({sequential / 300:.2%})")
    assert naive / 300 > 0.10
    assert sequential / 300 <= 0.08


def test_sequential_spending_matches_independent_two_look_integral():
    first, last = run_sequential_analysis([0, 0], [35, 100]).looks
    assert first.boundary == pytest.approx(norm.isf(0.025) / np.sqrt(0.35))
    assert first.boundary is not None and last.boundary is not None
    rho, noise = np.sqrt(0.35), np.sqrt(0.65)

    def conditional_crossing(z):
        upper = norm.sf((last.boundary - rho * z) / noise)
        lower = norm.cdf((-last.boundary - rho * z) / noise)
        return norm.pdf(z) * (upper + lower)

    extra, _ = quad(conditional_crossing, -first.boundary, first.boundary)
    assert first.alpha_spent + extra == pytest.approx(0.05, abs=1e-10)
    assert last.alpha_spent == pytest.approx(0.05)


def test_prefix_and_peeking_preset():
    frame = load_preset("peeking_false_alarm")
    result = run_sequential_analysis(frame["increment"], frame["information"])
    partial = run_sequential_analysis(frame["increment"][:4], frame["information"][:4], max_information=5)
    assert [look.boundary for look in partial.looks] == pytest.approx(
        [look.boundary for look in result.looks[:4]], abs=1e-10
    )
    assert partial.naive_stop == result.naive_stop
    assert partial.sequential_stop == result.sequential_stop
    assert result.naive_stop == 4
    assert result.sequential_stop is None
    with pytest.raises(ValueError, match="increasing"):
        run_sequential_analysis([0, 0], [2, 1])
