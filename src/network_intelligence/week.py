"""A typical week: the timetable, estimated from the recurring routes.

The file holds what trucks did on 22 days. Behind it are 1,504 recurring routes. For each of them we take the usual
starting time, the usual minutes to every stop, and the weekdays on which it usually runs. Repeated week after week,
that is a timetable. It holds no row of the original data, and a delay does to it what it does to the real days
(notebook 4 holds the two against each other).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MONDAY = pd.Timestamp("2018-09-10")


def routes(legs: pd.DataFrame, share: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per route (start clock, weekdays it runs) and one per stop (minutes from the start of the trip).

    A stop belongs to a route, and a weekday too, if it is there in at least this `share` of the cases.
    """
    d = legs.sort_values(["trip_id", "leg_no"])
    begins = d.groupby("trip_id").started_at.transform("min")
    after = lambda column: (d[column] - begins).dt.total_seconds() / 60  # noqa: E731
    d = d.assign(begins=begins, leave=after("departed_at"), arrive=after("ended_at"))
    trips = d.drop_duplicates("trip_id")
    clock = (trips.begins - trips.begins.dt.normalize()).dt.total_seconds() / 60
    turn = np.exp(1j * clock.to_numpy() * 2 * np.pi / 1440)
    mean = pd.DataFrame({"x": turn.real, "y": turn.imag}).groupby(trips.route_id.to_numpy()).mean()
    centre = pd.Series(np.angle(mean.x + 1j * mean.y) * 1440 / (2 * np.pi), mean.index)
    own = trips.route_id.to_numpy()
    away = (clock - centre.reindex(own).to_numpy() + 720) % 1440 - 720
    start = (centre + away.groupby(own).median()) % 1440
    # a truck of the 23:50 route that leaves at 00:10 still belongs to the evening before
    day = trips.begins.dt.normalize() + pd.to_timedelta(
        ((clock - start.reindex(own).to_numpy()) / 1440).round(), unit="D"
    )
    days = pd.date_range(day.min(), day.max()).dayofweek.value_counts()
    runs = pd.crosstab(own, day.dt.dayofweek.to_numpy()).reindex(columns=range(7), fill_value=0)
    on = runs.div(days.reindex(range(7)), axis=1) >= share
    route = pd.DataFrame({"start": start, "runs": trips.groupby("route_id").size()}).join(
        on.apply(lambda row: "".join("1" if v else "0" for v in row), axis=1).rename("days")
    )
    stops = d.groupby(["route_id", "origin", "destination"], as_index=False).agg(
        seen=("trip_id", "nunique"), leg_no=("leg_no", "median"), leave=("leave", "median"), arrive=("arrive", "median"),
        total_min=("total_min", "median"),
    )  # fmt: skip
    stops = stops[stops.seen >= share * route.runs.reindex(stops.route_id).to_numpy()]
    return route[route.days.str.contains("1")], stops.sort_values(["route_id", "leg_no", "leave"])


def typical(legs: pd.DataFrame, weeks: int = 3, share: float = 0.5) -> pd.DataFrame:
    """The typical week, written out `weeks` times as if it were a list of legs. Weeks start on a Monday."""
    return write_out(*routes(legs, share), weeks)


def write_out(route: pd.DataFrame, stops: pd.DataFrame, weeks: int = 3) -> pd.DataFrame:
    """The timetable of `routes` as a list of legs, week after week."""
    runs = [
        {"route_id": r.Index, "trip_id": f"{r.Index} {w}-{day}", "begins": MONDAY + pd.Timedelta(days=7 * w + day, minutes=r.start)}
        for r in route.itertuples() for w in range(weeks) for day in range(7) if r.days[day] == "1"
    ]  # fmt: skip
    d = pd.DataFrame(runs).merge(stops, on="route_id").sort_values(["trip_id", "leg_no", "leave"])
    d["leg_no"] = d.groupby("trip_id").cumcount() + 1
    d["departed_at"] = d.begins + pd.to_timedelta(d.leave, unit="min")
    d["ended_at"] = d.begins + pd.to_timedelta(d.arrive, unit="min")
    d["started_at"] = d.departed_at
    return d.assign(leg_id=np.arange(len(d))).drop(columns=["seen", "leave", "arrive"])
