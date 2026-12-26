"""PERT: three honest guesses instead of one number.

    a   a good day        beaten only one time in twenty
    m   the usual day     half the trucks are faster, half are slower
    b   a bad day         missed only one time in twenty

    expected time   t = (a + 4m + b) / 6
    spread          s = (b - a) / 3.3

The textbook divides by 6, because its a and b are the best and the worst one can imagine. Nobody can tell what the
worst is. One-in-twenty days are sturdier (Moder and Rodgers, 1968), and between those two points a bell curve is 3.3
spreads wide instead of 6.

Along a trip the expected times add up, and so do the squared spreads. A promise is the expected time plus a cushion:

    D = sum(t) + z * sqrt(sum(s^2))

PERT takes z from the bell curve and assumes that the legs' luck is independent. Trucks do neither quite, so z is
learnt from days the model has not seen: the z that would have kept the wanted share of promises.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = (0.05, 0.5, 0.95)
SPREAD = 3.3


def expected(points: np.ndarray) -> np.ndarray:
    """t for every row of (a, m, b)."""
    p = np.asarray(points, float)
    return (p[..., 0] + 4 * p[..., 1] + p[..., 2]) / 6


def spread(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, float)
    return (p[..., 2] - p[..., 0]) / SPREAD


def path(points: np.ndarray, trip) -> pd.DataFrame:
    """Expected time and spread of whole trips, from the three points of their legs."""
    legs = pd.DataFrame({"trip": np.asarray(trip), "mean": expected(points), "var": spread(points) ** 2})
    out = legs.groupby("trip", sort=False)[["mean", "var"]].sum()
    return out.assign(spread=np.sqrt(out.pop("var")))


def score(actual, mean, spread) -> np.ndarray:
    """How many spreads later than expected something was."""
    return (np.asarray(actual, float) - np.asarray(mean)) / np.maximum(np.asarray(spread), 1e-9)


def cushion(z: np.ndarray, share: float) -> float:
    """The z that would have kept this share of past promises."""
    n = len(z)
    return float(np.quantile(z, min(1.0, np.ceil((n + 1) * share) / n), method="higher"))


def chance(deadline, mean, spread, past: np.ndarray) -> np.ndarray:
    """The chance of making a deadline: the share of past trucks that had the same number of spreads to spare."""
    past = np.sort(past)
    return np.searchsorted(past, score(deadline, mean, spread), side="right") / len(past)
