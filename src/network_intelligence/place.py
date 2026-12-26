"""What a hub's place in the network says about the time of a leg.

A leg's time has two parts that behave differently, so each gets its own model:

    on the road   ln(driving time / map time)
    at the hub    ln(waiting before leaving + unloading after arriving)

Each is a smooth curve shared by all corridors plus the corridor's own habit, and the habit is learnt from the
corridor's own trucks and from corridors between similar hubs (kriging.py). Similar means near on the map, near in
Node2Vec space, or both.

Everything is estimated only from legs that had ended at the cut-off, so the estimate of a leg never contains it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .exam import corridor_means
from .kriging import Kriging, Smooth, company_distance, road_distance

PARTS = {
    "road": lambda d: np.log(d.drive_min / d.map_min).to_numpy(),
    "hub": lambda d: np.log((d.wait_min + d.unload_min).clip(lower=1)).to_numpy(),
}
VIEWS = {"hubs only": (), "the map": ("map",), "the network": ("network",), "map and network": ("map", "network")}
SMOOTH, KRIGING = ("knots", "middle", "spread", "coef"), ("t", "corridors", "mean", "runs")  # what has to be stored


@dataclass
class Place:
    """The two place models, fitted on the legs known at one moment."""

    hubs: list[str]
    where: np.ndarray  # latitude and longitude
    z: np.ndarray  # Node2Vec vectors. A hub that was never walked has zeros: nothing in common with anyone
    view: str = "map and network"
    smooth: dict[str, Smooth] = field(default_factory=dict)
    kriging: dict[str, Kriging] = field(default_factory=dict)

    def __post_init__(self):
        ways = {"map": lambda: road_distance(*self.where.T), "network": lambda: company_distance(self.z)}
        self.distances = {name: ways[name]() for name in VIEWS[self.view]}
        self.index = pd.Series(range(len(self.hubs)), self.hubs)

    @classmethod
    def learn(cls, known: pd.DataFrame, hubs: pd.DataFrame, z: pd.DataFrame, view: str = "map and network",
              steps: int = 25) -> Place:  # fmt: skip
        """`known`: legs that have ended. `hubs`: the hub table with lat and lon. `z`: the Node2Vec vectors."""
        self = cls(
            list(hubs.hub), hubs[["lat", "lon"]].to_numpy(float), z.reindex(hubs.hub).fillna(0.0).to_numpy(), view
        )
        for part, target in PARTS.items():
            y = target(known)
            self.smooth[part] = Smooth().fit(known, y)
            left = y - self.smooth[part].predict(known)
            means = corridor_means(known, left, self.index)
            self.kriging[part] = Kriging(self.distances).fit(*means, steps=steps)
        return self

    def habits(self, pairs: np.ndarray) -> pd.DataFrame:
        """The habit of corridors given as pairs of hub numbers, and how unsure we are of it."""
        out = {}
        for part, model in self.kriging.items():
            out[part], out[f"{part}_unsure"] = model.predict(pairs, spread=True)
        return pd.DataFrame(out)

    def features(self, legs: pd.DataFrame) -> pd.DataFrame:
        """For every leg: how slow the road and how many minutes at hubs, as its place in the network suggests."""
        pairs = np.column_stack([self.index[legs.origin], self.index[legs.destination]])
        unique, back = np.unique(pairs, axis=0, return_inverse=True)
        habit = self.habits(unique).iloc[np.ravel(back)].reset_index(drop=True)
        road = self.smooth["road"].predict(legs) + habit.road.to_numpy()
        hub = self.smooth["hub"].predict(legs) + habit.hub.to_numpy()
        size = legs.map_min.to_numpy()
        return pd.DataFrame({
            "place_road": road, "place_hub": hub, "place_total": np.log(np.exp(road) + np.exp(hub) / size),
            "place_road_habit": habit.road.to_numpy(), "place_hub_habit": habit.hub.to_numpy(),
            "place_road_unsure": habit.road_unsure.to_numpy(), "place_hub_unsure": habit.hub_unsure.to_numpy(),
        }, index=legs.index)  # fmt: skip

    # Plain arrays in one .npz file and no pickles: loading it can't run anyone's code.
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table = {"hubs": np.array(self.hubs), "where": self.where, "z": self.z.astype(np.float32), "view": self.view}
        for part in PARTS:
            table |= {f"{part} {n}": getattr(self.smooth[part], n) for n in SMOOTH}
            table |= {f"{part} {n}": getattr(self.kriging[part], n) for n in KRIGING}
        np.savez_compressed(path, **table)

    @classmethod
    def load(cls, path: Path) -> Place:
        with np.load(path, allow_pickle=False) as table:
            self = cls([str(h) for h in table["hubs"]], table["where"], table["z"].astype(float), str(table["view"]))
            for part in PARTS:
                self.smooth[part] = Smooth(**{n: table[f"{part} {n}"] for n in SMOOTH})
                self.kriging[part] = Kriging(self.distances).remember(*(table[f"{part} {n}"] for n in KRIGING))
        return self
