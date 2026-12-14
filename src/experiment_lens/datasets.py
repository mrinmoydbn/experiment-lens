"""Deterministic teaching fixtures, generated locally on demand."""

from collections.abc import Callable

import numpy as np
import pandas as pd


def checkout_conversion_win() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    treated = rng.permutation(np.repeat([False, True], 5_000))
    prior = rng.gamma(3, 12, len(treated))
    converted = rng.random(len(treated)) < (0.19 + 0.045 * treated)
    return pd.DataFrame({
        "variant": np.where(treated, "treatment", "control"),
        "converted": converted.astype(int),
        "pre_spend": prior,
        "revenue": 0.9 * prior + 4 * treated + converted * rng.gamma(4, 7, len(treated)),
        "latency_ms": rng.lognormal(5, 0.24, len(treated)),
    })


def broken_randomization_srm() -> pd.DataFrame:
    rng = np.random.default_rng(71)
    high_intent = rng.random(20_000) < 0.35
    # A broken router favors high-intent traffic in treatment.
    ranks = rng.random(len(high_intent)) + 0.55 * high_intent
    treated = np.zeros(len(high_intent), dtype=bool)
    treated[np.argsort(ranks)[-10_600:]] = True
    converted = rng.random(len(treated)) < (0.1 + 0.32 * high_intent)
    return pd.DataFrame({
        "variant": np.where(treated, "treatment", "control"),
        "converted": converted.astype(int),
    })


def peeking_false_alarm() -> pd.DataFrame:
    # Select a null draw for illustration. Calibration tests use unselected draws.
    rng = np.random.default_rng(1701)
    days = np.arange(1, 6)
    for increments in rng.standard_normal((10_000, len(days))):
        abs_z = np.abs(increments.cumsum() / np.sqrt(days))
        if max(abs_z[:3]) < 1.96 and 2.0 < abs_z[3] < 2.15 and abs_z[4] < 1.8:
            return pd.DataFrame({"day": days, "increment": increments, "information": days})
    raise RuntimeError("No illustrative null path found for the preset seed")


def regional_policy_did(*, violated: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(201)
    unit = np.repeat(np.arange(64), 10)
    period = np.tile(np.arange(-5, 5), 64)
    treated = unit >= 32
    post = period >= 0
    outcome = (
        20 + rng.normal(0, 1.8, 64)[unit] + 0.65 * period
        + 3.5 * (treated & post) + rng.normal(0, 0.75, len(unit))
    )
    if violated:
        outcome += 1.15 * treated * period
    return pd.DataFrame({
        "unit": unit, "period": period, "treated": treated.astype(int),
        "post": post.astype(int), "outcome": outcome,
    })


PRESETS: dict[str, Callable[[], pd.DataFrame]] = {
    "checkout_conversion_win": checkout_conversion_win,
    "broken_randomization_srm": broken_randomization_srm,
    "peeking_false_alarm": peeking_false_alarm,
    "regional_policy_did": regional_policy_did,
}


def load_preset(name: str) -> pd.DataFrame:
    """Return a fresh DataFrame for a named preset."""
    try:
        generate = PRESETS[name]
    except KeyError:
        raise ValueError(f"Unknown preset: {name}") from None
    return generate()
