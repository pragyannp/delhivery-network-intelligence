"""Puts the pieces of LIME together for the real model: why this time, and why this hub?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import lime, network, trips
from .eta import DESTINATION, LEG, ORIGIN, PLACE, ROAD, ROUTE, Eta
from .kriging import company_distance
from .place import Place

GROUPS = {
    "the road's own record": ROAD + ROUTE,
    "its place in the network": PLACE,
    "the hub it leaves": ORIGIN,
    "the hub it reaches": DESTINATION,
    "the hour and the day": ["start_hour", "weekday"],
    "length and kind of truck": [f for f in LEG if f not in ("start_hour", "weekday")],
}


NEAR = 120  # how many look-alikes are asked


class Explainer:
    def __init__(self, db, model: Eta, place: Place, legs: pd.DataFrame, hubs: pd.DataFrame, typical: pd.DataFrame):
        """`legs`: the training legs, for the hubs' traits. `typical`: the facts of ordinary legs, as background."""
        self.db, self.model, self.place, self.typical = db, model, place, typical
        self.usual = Eta(model.features, levels=(0.5,), boosters=[model.boosters[model.levels.index(0.5)]])
        self.traits = network.traits(legs, hubs)
        self.distance = pd.DataFrame(company_distance(place.z), place.hubs, place.hubs)

    def slower(self, facts: pd.DataFrame) -> np.ndarray:
        """The model's usual day, as ln(time / map time)."""
        return np.log(self.usual.points(facts)[:, 0]) - facts.log_map_min.to_numpy()

    def leg(self, facts: pd.DataFrame, **options) -> lime.Why:
        """Which groups of facts make this leg slower or quicker than an ordinary one?"""
        return lime.leg(self.slower, facts, self.typical, GROUPS, **options)

    def hub(self, leg: pd.DataFrame, known_until=None, **options) -> lime.Why:
        """`leg`: one planned leg. How would the model's answer change if its truck left from another, similar hub?

        The road's own record is hidden, so that the answer is about the hub and not about this one road.
        In minutes, for the map time of this leg.
        """
        row, hub = leg.iloc[[0]], leg.origin.iloc[0]
        size = float(row.map_min.iloc[0])
        own = self.traits.trucks[hub]
        alike = self.traits[self.traits.trucks >= min(own, np.log2(5))]  # a hub with a truck or two has no habits yet
        near = self.distance.loc[hub, alike.index].drop(hub, errors="ignore").nsmallest(NEAR)
        hubs = [hub, *near.index]
        asked = pd.concat([row] * len(hubs), ignore_index=True).assign(origin=hubs, route_id=None)
        facts = trips.facts(self.db, self.place, asked, known_until)
        facts[ROAD + ROUTE] = np.nan
        facts[["corridor_runs", "clock_runs", "route_runs"]] = 0
        says = pd.Series(size * np.exp(self.slower(facts)), hubs)
        stay = facts.origin_wait_this_hour.fillna(facts.origin_wait).fillna(facts.origin_wait.median())
        traits = self.traits.loc[hubs].assign(
            stay=np.log2(1 + stay.to_numpy()), roads_slow=facts.origin_drive_slowness.fillna(0).to_numpy()
        )
        return lime.place(lambda some: says[some].to_numpy(), hub, near, traits, near=NEAR, **options)
