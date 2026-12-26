"""The time of a leg: three boosted models, one for each of PERT's three points.

They learn ln(total time / map time), "how many times slower than the map", because that is comparable between a
20-minute hop and a two-day haul. What they are told about a leg:

    the leg itself     map time and distance, starting hour, weekday, kind of truck
    its records        what this route, this road and these two hubs did on earlier days (sql/02_features.sql)
    its place          what similar hubs in the network do (place.py), which is where Node2Vec comes in
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import pert, settings

LEG = ["log_map_min", "log_map_km", "map_speed", "is_ftl", "start_hour", "weekday", "leg_no", "legs_in_trip"]
ROAD = [
    "corridor_runs", "corridor_slowness", "corridor_slowness_p90", "corridor_spread", "corridor_slowness_last3",
    "corridor_drive_slowness", "corridor_wait", "corridor_unload", "wave_gap", "wave_gap_p25", "clock_slowness",
    "clock_wait", "clock_runs",
]  # fmt: skip
ROUTE = [
    "route_runs", "route_slowness", "route_slowness_p10", "route_slowness_p90", "route_slowness_last3", "route_wait",
    "route_unload", "route_wave_gap",
]  # fmt: skip
ORIGIN = ["origin_runs", "origin_wait", "origin_wait_this_hour", "origin_drive_slowness"]
DESTINATION = ["destination_runs", "destination_unload", "destination_drive_slowness"]
PLACE = [
    "place_road", "place_hub", "place_total", "place_road_habit", "place_hub_habit", "place_road_unsure",
    "place_hub_unsure",
]  # fmt: skip
RECORDS = LEG + ROAD + ROUTE + ORIGIN + DESTINATION
FEATURES = RECORDS + PLACE

PARAMS = {
    "objective": "quantile", "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 15, "lambda_l2": 5.0,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.35,
    "seed": settings.SEED, "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbose": -1,
}  # fmt: skip
ROUNDS = 600


def slowness(legs: pd.DataFrame) -> np.ndarray:
    """What the model learns: the natural log of (door-to-door time / map time)."""
    return np.log(legs["total_min"].to_numpy() / legs["map_min"].to_numpy())


@dataclass
class Eta:
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    rounds: int = ROUNDS
    levels: tuple[float, ...] = pert.LEVELS
    boosters: list[lgb.Booster] = field(default_factory=list)
    card: dict = field(default_factory=dict)

    def fit(self, table: pd.DataFrame, y: np.ndarray) -> Eta:
        data = lgb.Dataset(table[self.features], y, free_raw_data=False)
        self.boosters = [lgb.train({**PARAMS, "alpha": q}, data, self.rounds) for q in self.levels]
        return self

    def points(self, table: pd.DataFrame) -> np.ndarray:
        """a, m and b in minutes, one row per leg. Sorting keeps a good day shorter than a bad one."""
        logs = np.column_stack([b.predict(table[self.features]) for b in self.boosters])
        return np.exp(np.sort(logs, axis=1)) * np.exp(table["log_map_min"].to_numpy())[:, None]

    # Saved as plain text (LightGBM's own format and JSON), so nothing has to be unpickled to load it.
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for q, booster in zip(self.levels, self.boosters, strict=True):
            booster.save_model(folder / f"q{round(q * 100):02d}.txt")
        card = {"levels": list(self.levels), "features": self.features, **self.card}
        (folder / "model.json").write_text(json.dumps(card, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> Eta:
        card = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        levels = tuple(card.pop("levels"))
        boosters = [lgb.Booster(model_file=folder / f"q{round(q * 100):02d}.txt") for q in levels]
        return cls(features=card.pop("features"), levels=levels, boosters=boosters, card=card)
