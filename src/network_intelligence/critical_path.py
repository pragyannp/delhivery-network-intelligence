"""CPM: how late may something be before it matters to anyone else?

Every recurring route is a project that has been done before, so each of its legs has a usual time of arriving,
leaving and ending. The difference to that clock is a real lateness, in minutes, and we can watch what it does at
the next hub:

    delay passed on = max(0, delay - float),        float = usual stop - what the stop really needs

`turnaround` finds what a stop really needs, by trying every answer and keeping the one that explains the trucks best.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["route_id", "origin", "destination"]
CLOCKS = ["started_at", "departed_at", "ended_at"]


def _clock(when: pd.Series) -> np.ndarray:
    return (when.dt.hour * 60 + when.dt.minute + when.dt.second / 60).to_numpy()


def _around(minutes: np.ndarray) -> np.ndarray:
    """Differences between clock times, from -12 to +12 hours."""
    return (minutes + 720) % 1440 - 720


def usual_clock(legs: pd.DataFrame) -> pd.DataFrame:
    """When each leg of each route usually starts, leaves and ends, and how punctually it does so (0 to 1)."""
    key = pd.MultiIndex.from_frame(legs[KEY])
    out = pd.DataFrame({"runs": legs.groupby(KEY).size()})
    for name in CLOCKS:
        turn = np.exp(1j * _clock(legs[name]) * 2 * np.pi / 1440)
        mean = pd.DataFrame({"x": turn.real, "y": turn.imag}, key).groupby(level=[0, 1, 2]).mean()
        centre = pd.Series(np.angle(mean.x + 1j * mean.y) * 1440 / (2 * np.pi), mean.index)
        away = pd.Series(_around(_clock(legs[name]) - centre.reindex(key).to_numpy()), key)
        out[name] = (centre + away.groupby(level=[0, 1, 2]).median()) % 1440
        out[f"{name}_steady"] = np.hypot(mean.x, mean.y)
    return out.join(legs.groupby(KEY).wait_min.median().rename("usual_stop"))


def lateness(legs: pd.DataFrame, usual: pd.DataFrame, runs: int = 4, steady: float = 0.8) -> pd.DataFrame:
    """Minutes late at the start, at leaving and at the end, for legs whose route has a real timetable."""
    out = legs.join(usual, on=KEY, rsuffix="_usual", how="inner")
    out = out[(out.runs >= runs) & (out[[f"{c}_steady" for c in CLOCKS]] > steady).all(axis=1)]
    late = {f"late_{c[:-3]}": _around(_clock(out[c]) - out[f"{c}_usual"].to_numpy()) for c in CLOCKS}
    return out.assign(**late)


def passed_on(delay, stop, need: float) -> np.ndarray:
    """CPM's rule for one truck: the part of the delay that the planned stop can't swallow."""
    return np.maximum(0.0, np.asarray(delay, float) - np.maximum(0.0, np.asarray(stop, float) - need))


def later_legs(late: pd.DataFrame) -> pd.DataFrame:
    """Trucks that arrive 15 minutes to 8 hours late at a hub from which they have to go on."""
    return late[(late.leg_no > 1) & late.late_started.between(15, 480)]


def turnaround(late: pd.DataFrame, tries=range(0, 241, 10)) -> pd.Series:
    """Mean error of the rule for every possible need, in minutes. The lowest one is our answer."""
    d = later_legs(late)
    return pd.Series(
        {n: np.abs(d.late_departed - passed_on(d.late_started, d.usual_stop, n)).mean() for n in tries}, name="error"
    )
