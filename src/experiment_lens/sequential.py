"""Two-sided Lan-DeMets O'Brien-Fleming efficacy monitoring."""

from functools import lru_cache
from math import ceil, sqrt

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import ndtr, roots_legendre
from scipy.stats import norm

from experiment_lens.schemas import SequentialLook, SequentialResult
from experiment_lens.stats_core import check_alpha, vector

# The smallest numerical spending increment. Smaller amounts carry to the next look.
_SPENDING_RESOLUTION = 1e-14


@lru_cache(maxsize=64)
def _boundaries(fractions: tuple[float, ...], alpha: float) -> tuple[tuple[float | None, float], ...]:
    cutoff = float(norm.isf(alpha / 2))
    spending = 2 * ndtr(-cutoff / np.sqrt(fractions))
    active = (spending > _SPENDING_RESOLUTION)
    active_fractions = np.asarray(fractions)[active]
    order = 64
    if len(active_fractions) > 1:
        min_step = float(np.min(np.diff(active_fractions) / active_fractions[1:]))
        if min_step <= (32 / 1024) ** 2:
            raise ValueError("Information fractions are too closely spaced for reliable boundary integration")
        order = max(order, ceil(32 / sqrt(min_step)))
    nodes, weights = roots_legendre(order)
    previous, spent = 0.0, 0.0
    grid, mass = np.array([]), np.array([])
    results: list[tuple[float | None, float]] = []

    for index, (fraction, target) in enumerate(zip(fractions, spending, strict=True)):
        increment = float(target - spent)
        if increment <= _SPENDING_RESOLUTION:
            results.append((None, spent))
            continue
        if previous == 0:
            boundary = float(norm.isf(increment / 2))
        else:
            # Under H0, Z_new | Z_old is normal with mean rho * Z_old.
            rho = sqrt(previous / fraction)
            noise = sqrt((fraction - previous) / fraction)
            centers = rho * grid

            def crossing_error(b: float) -> float:
                tails = ndtr((centers - b) / noise) + ndtr((-centers - b) / noise)
                return float(mass @ tails) - increment

            boundary = brentq(crossing_error, 0, 12, xtol=1e-12)

        if index < len(fractions) - 1:
            next_grid = nodes * boundary
            density = norm.pdf(next_grid)
            if previous:
                kernels = norm.pdf((next_grid[:, None] - centers) / noise) / noise
                density = kernels @ mass
            mass = density * weights * boundary
            if abs(float(mass.sum()) - (1 - target)) > 1e-9:
                raise ValueError("Sequential boundary integration did not converge for these information times")
            grid = next_grid
        previous, spent = fraction, float(target)
        results.append((boundary, spent))
    return tuple(results)


def run_sequential_analysis(
    increments: ArrayLike, information: ArrayLike, max_information: float | None = None,
    alpha: float = 0.05,
) -> SequentialResult:
    """Monitor independent score increments with null variance equal to information gained."""
    check_alpha(alpha)
    if alpha <= _SPENDING_RESOLUTION:
        raise ValueError("Sequential alpha must exceed the numerical spending resolution")
    scores = vector(increments, "Score increments")
    times = vector(information, "Cumulative information")
    if len(times) == 0 or len(scores) != len(times) or times[0] <= 0 or (np.diff(times) <= 0).any():
        raise ValueError("Supply one increment per positive, strictly increasing information value")
    maximum = float(times[-1]) if max_information is None else max_information
    if not np.isfinite(maximum) or maximum < times[-1]:
        raise ValueError("Planned maximum information must be finite and at least the latest look")
    fractions = tuple(float(value) for value in times / maximum)
    if min(fractions) <= 0 or any(a >= b for a, b in zip(fractions, fractions[1:])):
        raise ValueError("Information fractions must be positive and numerically distinct")

    z_scores = vector(np.cumsum(scores) / np.sqrt(times), "Cumulative z-scores")
    naive = float(norm.isf(alpha / 2))
    looks = [
        SequentialLook(look=index, information_fraction=fraction, z=z, boundary=boundary,
                       alpha_spent=spent, naive_significant=abs(z) >= naive,
                       sequential_significant=boundary is not None and abs(z) >= boundary)
        for index, (fraction, z, (boundary, spent))
        in enumerate(zip(fractions, z_scores, _boundaries(fractions, alpha), strict=True), start=1)
    ]
    naive_stop = next((look.look for look in looks if look.naive_significant), None)
    safe_stop = next((look.look for look in looks if look.sequential_significant), None)
    if naive_stop is not None and safe_stop is None:
        diagnosis = "A fixed-horizon cutoff crossed during monitoring, but the sequential design found no stopping signal."
    elif safe_stop is not None:
        diagnosis = f"The sequential efficacy boundary first crossed at look {safe_stop}."
    else:
        diagnosis = "Neither cutoff crossed. Continue only to the planned information limit."
    return SequentialResult(looks=looks, naive_stop=naive_stop, sequential_stop=safe_stop, diagnosis=diagnosis)
