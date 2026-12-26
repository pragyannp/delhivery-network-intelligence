"""A small invented data set with the same columns as the real one and a truth we know.

It exists so that the tests can run anywhere, without the real file. It says nothing about any company.
"""

from itertools import pairwise

import numpy as np
import pandas as pd

HUBS = [f"IND{100000 + 7 * i}AAA" for i in range(12)]


def places(folder):
    """Where the invented hubs are. Written like data/reference/hub_locations.csv."""
    r = np.random.default_rng(0)
    table = pd.DataFrame({"hub": HUBS, "lat": r.uniform(18, 28, len(HUBS)), "lon": r.uniform(73, 85, len(HUBS))})
    table.to_csv(folder / "places.csv", index=False)
    return folder / "places.csv"


def make(trips: int = 1500, seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the raw snapshots, and the true phases of each leg to check the SQL against."""
    rng = np.random.default_rng(seed)
    place = rng.uniform(0, 400, (len(HUBS), 2))
    slow_hub = rng.lognormal(4.2, 1.0, len(HUBS))
    far = np.hypot(*(place[:, None] - place[None]).transpose(2, 0, 1))
    roads = np.argsort(far, axis=1)[:, 1:5]  # every hub sends trucks to its four nearest, and very rarely elsewhere
    snapshots, truth = [], []
    for t in range(trips):
        day = rng.integers(0, 22)
        clock = pd.Timestamp("2018-09-12") + pd.Timedelta(days=int(day), minutes=int(rng.integers(0, 1440)))
        created, split = clock, "training" if day < 15 else "test"
        stops = [int(rng.integers(len(HUBS)))]
        for _ in range(rng.integers(1, 4)):
            near = rng.random() > 0.03
            onward = [h for h in (roads[stops[-1]] if near else range(len(HUBS))) if h not in stops]
            if onward:
                stops.append(int(rng.choice(onward)))
        if len(stops) < 2:
            stops.append(int(roads[stops[0]][0]))
        kind = rng.choice(["FTL", "Carting"])
        for a, b in pairwise(stops):
            km = float(np.hypot(*(place[a] - place[b]))) * 1.3 + 10
            on_map = max(6, round(km / 55 * 60))
            wait, unload = round(float(slow_hub[a] * rng.lognormal(0, 0.3))), round(float(rng.lognormal(2, 0.4)))
            driving = max(9, round(on_map * float(rng.lognormal(0.7, 0.15))))
            leave = clock + pd.Timedelta(minutes=wait)
            end = leave + pd.Timedelta(minutes=driving + unload)
            for share in np.linspace(1, 0.2, rng.integers(1, 6)):
                to_go = round(driving * share)
                seen_at = leave + pd.Timedelta(minutes=driving - to_go)
                snapshots.append(
                    {
                        "data": split,
                        "trip_creation_time": created,
                        "route_schedule_uuid": f"route-{a}-{len(stops)}",
                        "route_type": kind,
                        "trip_uuid": f"trip-{t}",
                        "source_center": HUBS[a],
                        "source_name": f"City{a}_Test_H (State{a % 3})",
                        "destination_center": HUBS[b],
                        "destination_name": f"City{b}_Test_H (State{b % 3})",
                        "od_start_time": clock,
                        "od_end_time": end,
                        "start_scan_to_end_scan": float(wait + driving + unload),
                        "cutoff_timestamp": seen_at,
                        "actual_distance_to_destination": km / 1.3 * share,
                        "actual_time": float(to_go),
                        "osrm_time": float(round(on_map * share)),
                        "osrm_distance": km * share,
                    }
                )
            truth.append((f"trip-{t}", HUBS[a], HUBS[b], wait, driving, unload))
            clock = end
    return pd.DataFrame(snapshots), pd.DataFrame(
        truth, columns=["trip_id", "origin", "destination", "wait", "drive", "unload"]
    )
