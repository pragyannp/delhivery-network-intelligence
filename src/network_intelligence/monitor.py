"""After launch: when should we stop trusting the model?

Three questions, asked every day. Do the inputs still look like the ones it learned from (drift)?
Are 90% promises still kept 90% of the time (coverage)? Do the errors pile up on one side (CUSUM)?
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def drift(then: pd.Series, now: pd.Series, bins: int = 10) -> float:
    """Population stability index. Rule of thumb: under 0.1 no change, 0.1 to 0.25 look at it, over 0.25 act."""
    then, now = then.dropna(), now.dropna()
    edges = np.unique(np.quantile(then, np.linspace(0, 1, bins + 1)[1:-1]))
    share = [
        np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x) for x in (then, now)
    ]
    p, q = (np.clip(s, 1e-4, None) for s in share)
    return float(((q - p) * np.log(q / p)).sum())


def cusum(z: np.ndarray, slack: float = 0.25) -> np.ndarray:
    """Page's CUSUM: add up how much slower than expected each leg was, and never let the sum go below zero.

        C_t = max(0, C_{t-1} + z_t - slack)

    Ordinary bad luck cancels out. A lasting change doesn't.
    """
    out, c = np.empty(len(z)), 0.0
    for i, value in enumerate(z):
        c = max(0.0, c + value - slack)
        out[i] = c
    return out


def alarm_line(
    z: np.ndarray, legs_between_false_alarms: int, slack: float = 0.25, runs: int = 200, seed: int = 7
) -> float:
    """How high the CUSUM may go before we worry: high enough that luck alone crosses it about once in this many legs.

    Found by reshuffling past surprises, so no bell curve has to be assumed.
    """
    rng = np.random.default_rng(seed)
    peaks = np.zeros(runs)
    c = np.zeros(runs)
    for _ in range(legs_between_false_alarms):
        c = np.maximum(0.0, c + rng.choice(z, runs) - slack)
        peaks = np.maximum(peaks, c)
    return float(np.quantile(peaks, np.exp(-1)))  # chance of no alarm in one average gap is 1/e


def first_alarm(c: np.ndarray, line: float) -> int | None:
    over = np.flatnonzero(c > line)
    return int(over[0]) if len(over) else None
