"""How far does a delay travel? CPM on the trucks that really ran.

In a construction project the activities are tied together once. Here they are tied every day anew: a truck can't
leave before it has arrived and been turned round, and a parcel that changes trucks needs one that leaves later.
Unrolled in time the network has no loops, so the forward pass of the critical path method works on it:

    a truck      its next leg starts   max(arrival + handling, planned start)
                 delay passed on     = max(0, delay - float),       float = planned stop - handling
    a parcel     its next truck is the first on its road to leave after   arrival + handling
                 delay passed on     = 0                            if the delay is within the float
                                     = wait for the next truck      if it is not

The work is done in C++ (cpp/cascade.cpp). `by_hand` is the same thing in plain Python, slow but easy to read, and
the tests hold the two against each other.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .cpp import library

HANDLING = 60.0  # minutes to unload, sort and load. Learnt from the trucks: see critical_path.turnaround
WINDOW = 360.0  # an event holds every truck that leaves the hub within six hours
HORIZON = 72 * 60.0  # we follow the parcels that should arrive within three days


def _pointer(kind):
    return np.ctypeslib.ndpointer(kind, flags="C")


@dataclass
class Event:
    """What one delay did. One row per hub, and one per truck leg."""

    hubs: pd.DataFrame
    trucks: pd.DataFrame

    @property
    def summary(self) -> dict[str, float]:
        h = self.hubs
        late = h.lost >= 1
        return {
            "hubs reached": len(h),
            "hubs late": int(late.sum()),
            "connections missed": int(h.missed.sum()),
            "saved by float": int((h.parent_late & ~late).sum()),
            "hours lost, typical late hub": float(h.lost[late].median() / 60) if late.any() else 0.0,
            "trucks late": len(self.trucks),
        }


class Timetable:
    """Every truck leg of the file as an event network."""

    def __init__(self, legs: pd.DataFrame, handling: float = HANDLING):
        self.handling = handling
        self.hubs = sorted(set(legs.origin) | set(legs.destination))
        self.index = pd.Series(range(len(self.hubs)), self.hubs)
        self.zero = legs.started_at.min().normalize()
        minutes = lambda t: (t - self.zero).dt.total_seconds().to_numpy() / 60  # noqa: E731
        t = pd.DataFrame({
            "leg_id": legs.leg_id.to_numpy(), "trip_id": legs.trip_id.to_numpy(), "leg_no": legs.leg_no.to_numpy(),
            "i": self.index[legs.origin].to_numpy(), "j": self.index[legs.destination].to_numpy(),
            "leave": minutes(legs.departed_at), "arrive": minutes(legs.ended_at), "total": legs.total_min.to_numpy(),
        })  # fmt: skip
        t = t[t.i != t.j].sort_values(["i", "j", "leave", "leg_id"]).reset_index(drop=True)
        t["corridor"] = t.groupby(["i", "j"], sort=True).ngroup()
        after = t.reset_index().merge(
            t.assign(leg_no=t.leg_no - 1).reset_index(), on=["trip_id", "leg_no"], suffixes=("", "_next")
        )
        after = after[after.j == after.i_next].set_index("index")
        t["next"] = after.index_next.reindex(t.index).fillna(-1).astype(int)
        t["stop"] = (after.leave_next - after.arrive).reindex(t.index).fillna(0.0).clip(lower=0)
        self.legs = t
        self.days = (t.leave.max() - t.leave.min()) / 1440
        c = t.groupby("corridor").agg(i=("i", "first"), j=("j", "first"), n=("i", "size"), usual=("total", "median"))
        c["gap"] = self.days * 1440 / c.n
        self.corridors = c
        # the usual way from hub to hub: what the drive takes, plus half the time between two trucks
        self.cost = csr_matrix((c.usual + c.gap / 2, (c.i, c.j)), shape=(len(self.hubs),) * 2)
        self.number = {(i, j): k for k, i, j in zip(c.index, c.i, c.j, strict=True)}
        self._arrays = [
            np.r_[0, c.n.cumsum()].astype(np.int32), c.i.to_numpy(np.int32), c.gap.to_numpy(float),
            t.leave.to_numpy(float), t.arrive.to_numpy(float), t.next.to_numpy(np.int32), t.stop.to_numpy(float),
        ]  # fmt: skip

    def tree(self, hub: int) -> tuple[np.ndarray, np.ndarray]:
        """Hubs from near to far, and for every hub the corridor that leads to it (-1: can't be reached)."""
        far, before = dijkstra(self.cost, indices=hub, return_predecessors=True)
        order = np.argsort(far, kind="stable")[: np.isfinite(far).sum()]
        by = np.full(len(self.hubs), -1, np.int32)
        for k in order[1:]:
            by[k] = self.number[before[k], k]
        return order.astype(np.int32), by

    def minute(self, when) -> float:
        return (pd.Timestamp(when) - self.zero).total_seconds() / 60

    def hold(self, hub: str, when, held: float, window: float = WINDOW, horizon: float = HORIZON) -> Event:
        """Every truck that leaves `hub` in the `window` minutes after `when` leaves `held` minutes late."""
        h = int(self.index[hub])
        start = self.minute(when) if not isinstance(when, (int, float)) else float(when)
        order, by = self.tree(h)
        n, legs = len(self.hubs), len(self.legs)
        leg, got = np.empty(n, np.int32), np.empty(n, np.int32)
        planned, delayed, late = np.empty(n), np.empty(n), np.empty(legs)
        run = library("cascade").cascade_one
        whole, real, i32, f64 = ctypes.c_int64, ctypes.c_double, _pointer(np.int32), _pointer(np.float64)
        run.argtypes = [whole, whole, i32, i32, *[f64] * 3, i32, f64, i32, i32, whole, whole, *[real] * 5, i32, i32,
                        f64, f64, f64]  # fmt: skip
        if run(n, len(self.corridors), *self._arrays, order, by, len(order), h, start, float(held), float(window),
               self.handling, float(horizon), leg, got, planned, delayed, late):  # fmt: skip
            raise ValueError("The cascade refused these settings")
        return self._event(h, start, by, leg, got, planned, delayed, late)

    def _event(self, h, start, by, leg, got, planned, delayed, late) -> Event:
        on = np.flatnonzero(leg >= 0)
        c = self.corridors
        out = pd.DataFrame({
            "hub": [self.hubs[k] for k in on], "from": [self.hubs[c.i.iloc[by[k]]] for k in on],
            "planned": planned[on] - start, "delayed": delayed[on] - start, "lost": (delayed - planned)[on],
            "missed": got[on] != leg[on], "leg": leg[on], "got": got[on],
        })  # fmt: skip
        lost = dict(zip(out.hub, out.lost, strict=True)) | {self.hubs[h]: np.inf}
        out["parent_late"] = [lost.get(f, 0.0) >= 1 for f in out["from"]]
        touched = np.flatnonzero(late > 0)
        trucks = self.legs.iloc[touched].assign(late=late[touched])
        return Event(out, trucks)

    def many(self, hubs: list[str], starts: np.ndarray, held: np.ndarray, window: float = WINDOW,
             horizon: float = HORIZON) -> pd.DataFrame:  # fmt: skip
        """The totals of many events at once: event e happens at hubs[e], at minute starts[e], for held[e] minutes."""
        names = sorted(set(hubs))
        trees = [self.tree(int(self.index[h])) for h in names]
        n = len(self.hubs)
        order, by = np.zeros((len(names), n), np.int32), np.array([b for _, b in trees], np.int32)
        size = np.array([len(o) for o, _ in trees], np.int64)
        for row, (o, _) in zip(order, trees, strict=True):
            row[: len(o)] = o
        of = pd.Series(range(len(names)), names)[list(hubs)].to_numpy(np.int32)
        out = np.empty((len(of), 6))
        run = library("cascade").cascade_many
        whole, real, i32, f64 = ctypes.c_int64, ctypes.c_double, _pointer(np.int32), _pointer(np.float64)
        run.argtypes = [whole, whole, i32, i32, *[f64] * 3, i32, f64, i32, i32, _pointer(np.int64), i32, whole, f64,
                        f64, real, real, real, f64]  # fmt: skip
        run(n, len(self.corridors), *self._arrays, order.ravel(), by.ravel(), size, of, len(of),
            np.ascontiguousarray(starts, float), np.ascontiguousarray(held, float), float(window), self.handling,
            float(horizon), out)  # fmt: skip
        names = ["hubs_reached", "hubs_late", "missed", "hours_lost", "trucks_held", "legs_late"]
        return pd.DataFrame(out, columns=names).assign(hub=list(hubs), start=starts, held=held)

    def connections(self, arrivals: pd.DataFrame, later) -> pd.DataFrame:
        """What happens to the parcels that change trucks if these trucks arrive `later` minutes later?

        arrivals: rows of `self.legs`. later: one number, or one per arrival (negative: they come earlier).
        One row comes back for every onward road that lies on the usual way from where the truck came from.
        `weight` is that road's share of the onward trucks, so that a truck's load counts as one. `float` is the
        slack of the connection, `lost` the wait for the next truck (0 if the connection holds).
        """
        first, leave = self._arrays[0], self._arrays[3]
        far = self._between(np.unique(arrivals.i))
        roads = self.corridors.reset_index()
        d = arrivals[["i", "j", "arrive", "trip_id"]].rename(columns={"i": "came", "j": "at"})
        d = d.assign(arrival=arrivals.index, later=later)
        d = d.merge(roads[["corridor", "i", "j", "n"]].rename(columns={"i": "at", "j": "to"}), on="at")
        cost = self.cost.tocsr()
        step = np.asarray(cost[d.came, d["at"]]).ravel() + np.asarray(cost[d["at"], d.to]).ravel()
        d = d[(d.to != d.came) & (np.abs(far[d.came, d.to] - step) < 1e-6)]
        own = self.legs.loc[d.arrival, "next"].to_numpy()
        d = d[~((own >= first[d.corridor]) & (own < first[d.corridor + 1]))]  # those parcels stay on their truck
        d["weight"] = d.n / d.groupby("arrival").n.transform("sum")
        key = self.legs.corridor.to_numpy() * 1e7 + leave  # one long clock, so that all roads are searched at once
        ready = d.arrive.to_numpy() + self.handling
        planned, got = (
            np.searchsorted(key, d.corridor.to_numpy() * 1e7 + ready + x) for x in (0.0, d.later.to_numpy())
        )
        end = first[d.corridor.to_numpy() + 1]
        ok = np.maximum(planned, got) < end  # the file has to go on for long enough to know
        d, planned, got, ready = d[ok], planned[ok], got[ok], ready[ok]
        return d.assign(float=leave[planned] - ready, lost=leave[got] - leave[planned])

    def _between(self, sources: np.ndarray) -> np.ndarray:
        out = np.full((len(self.hubs),) * 2, np.inf)
        out[sources] = dijkstra(self.cost, indices=sources)
        return out


def by_hand(t: Timetable, hub: str, start: float, held: float, window: float = WINDOW, horizon: float = HORIZON):
    """The same forward pass without C++, for reading and for checking. Returns the minutes lost at every hub."""
    h, legs, c = int(t.index[hub]), t.legs, t.corridors
    late: dict[int, float] = {}
    for leg in legs[(legs.i == h) & (legs.leave >= start) & (legs.leave < start + window)].index:
        delay = held
        while leg >= 0 and delay > 0:
            late[leg] = max(late.get(leg, 0.0), delay)
            delay = max(0.0, delay - max(0.0, legs.stop[leg] - t.handling))
            leg = legs.next[leg]
    order, by = t.tree(h)
    plan, got, planned, delayed = {}, {}, {}, {}
    for k in order[1:]:
        corridor, at = by[k], c.i[by[k]]
        rows = legs[legs.corridor == corridor]
        leg = None
        if at == h:
            ready = ready_late = start
        elif at not in plan:
            continue
        else:
            ready, ready_late = planned[at] + t.handling, delayed[at] + t.handling
            on = legs.next[plan[at]]
            if on in rows.index:
                leg = on
                if got[at] == plan[at]:  # the parcels stay on their truck
                    if legs.arrive[on] <= start + horizon:
                        plan[k] = got[k] = on
                        planned[k], delayed[k] = legs.arrive[on], legs.arrive[on] + late.get(on, 0.0)
                    continue
        if leg is None:
            later = rows.index[rows.leave >= ready]
            leg = later[0] if len(later) else None
        if leg is None or legs.arrive[leg] > start + horizon:
            continue
        plan[k], planned[k] = leg, legs.arrive[leg]
        possible = [r for r in rows.index if r >= leg and legs.leave[r] + late.get(r, 0.0) >= ready_late]
        if possible:
            got[k], delayed[k] = possible[0], legs.arrive[possible[0]] + late.get(possible[0], 0.0)
        else:
            got[k] = -1
            delayed[k] = max(ready_late, rows.leave.max()) + c.gap[corridor] + legs.arrive[leg] - legs.leave[leg]
        delayed[k] = max(delayed[k], planned[k])
    return pd.Series({t.hubs[k]: delayed[k] - planned[k] for k in plan}, dtype=float)
