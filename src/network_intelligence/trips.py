"""Whole trips, planned the way a planner has to: before the truck has set off.

For the second leg nobody knows yet when it will start. So the legs are planned one after the other, on a clock: each
starts when the legs before it are expected to end. That matters, because a truck that reaches a hub at 7 in the
evening stands for much longer than one that comes at 2 at night.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import pert
from .eta import Eta
from .place import Place
from .warehouse import leg_requests, make_features

POINTS = ["a", "m", "b"]


def facts(db, place: Place, legs: pd.DataFrame, known_until=None) -> pd.DataFrame:
    """Everything the model is told about these legs, in their order. By default history stops at the midnight before."""
    asked = leg_requests(legs).assign(request_id=np.arange(len(legs)))
    if known_until is not None:
        asked["known_until"] = known_until
    return make_features(db, asked).join(place.features(legs.reset_index(drop=True)))


def plan(db, model: Eta, place: Place, legs: pd.DataFrame, shift=(0.0, 0.0, 0.0)) -> pd.DataFrame:
    """a, m and b for every leg, each planned from the start of its trip. Keeps the order of `legs`."""
    order = legs.index
    legs = legs.sort_values(["trip_id", "leg_no"])
    begins = legs.groupby("trip_id").started_at.transform("min")
    trip = legs.trip_id.astype("category").cat.codes.to_numpy()
    passed = np.zeros(trip.max() + 1)  # minutes since each trip began
    out = pd.DataFrame(np.nan, legs.index, POINTS)
    for n in range(1, int(legs.leg_no.max()) + 1):
        now = (legs.leg_no == n).to_numpy()
        if not now.any():
            continue
        starts = begins[now] + pd.to_timedelta(np.round(passed[trip[now]] * 60), unit="s")
        table = facts(db, place, legs[now].assign(started_at=starts), begins[now].dt.normalize().to_numpy())
        points = model.points(table) * np.exp(shift)
        out.loc[now, POINTS] = points
        passed[trip[now]] += pert.expected(points)
    return out.reindex(order)


def summed(legs: pd.DataFrame, points: pd.DataFrame, only: pd.Series) -> pd.DataFrame:
    """One row per trip: the actual time, PERT's expected time and its spread. `only`: which trips to keep, by id."""
    d = legs.loc[points.index]
    whole = (d.groupby("trip_id").leg_id.transform("size") == d.legs_in_trip) & d.trip_id.map(only).fillna(
        False
    ).astype(bool)
    out = pert.path(points[whole].to_numpy(), d.trip_id[whole])
    trip = d[whole].groupby("trip_id", sort=False)
    return out.assign(
        actual=trip.total_min.sum(), legs=trip.size(), map_min=trip.map_min.sum(), start=trip.started_at.min()
    )
