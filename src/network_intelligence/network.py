"""The hubs as a directed, weighted graph, and what can be said about each hub in plain words."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from .kriging import road_distance


def corridors(legs: pd.DataFrame) -> pd.DataFrame:
    return legs.groupby(["origin", "destination"], as_index=False).agg(
        trucks=("leg_id", "size"), map_min=("map_min", "median"), total_min=("total_min", "median")
    )


def by_type_and_time(legs: pd.DataFrame) -> pd.DataFrame:
    """The graph's edges as the planners see them: actual against map time, by kind of truck and part of the day."""
    part = pd.cut(legs.started_at.dt.hour, [-1, 5, 11, 17, 23], labels=["night", "morning", "afternoon", "evening"])
    d = legs.assign(part=part, ratio=legs.total_min / legs.map_min)
    return d.groupby(["origin", "destination", "truck_type", "part"], observed=True, as_index=False).agg(
        trucks=("leg_id", "size"), slowness=("ratio", "median"), total_min=("total_min", "median")
    )


def graph(legs: pd.DataFrame) -> nx.DiGraph:
    columns = ["trucks", "map_min", "total_min"]
    return nx.from_pandas_edgelist(corridors(legs), "origin", "destination", columns, create_using=nx.DiGraph)


def between(legs: pd.DataFrame) -> pd.Series:
    """Betweenness: how many of the fastest ways between two other hubs lead through this one."""
    return pd.Series(nx.betweenness_centrality(graph(legs), weight="total_min"), name="between")


TRAITS = {
    "stay": "How long trucks stand there at this hour",
    "roads_slow": "How slow its roads are",
    "trucks": "How many trucks it sends",
    "roads": "How many roads start there",
    "between": "How often it lies on the way",
    "night": "How many leave at night",
    "ftl": "How many are full trucks",
    "long": "How long its roads are",
    "remote": "How far it is from a big hub",
    "north": "How far north it lies",
    "east": "How far east it lies",
}


def traits(legs: pd.DataFrame, hubs: pd.DataFrame, big: int = 20) -> pd.DataFrame:
    """Readable facts about every hub that sends trucks. Counts are on a log scale, so that twice as many is one step."""
    out = legs.groupby("origin").agg(
        trucks=("leg_id", "size"), roads=("destination", "nunique"), ftl=("truck_type", lambda t: (t == "FTL").mean()),
        long=("map_min", "median"), night=("departed_at", lambda t: ((t.dt.hour >= 20) | (t.dt.hour < 6)).mean()),
    )  # fmt: skip
    out["between"] = np.log1p(between(legs).reindex(out.index).fillna(0) * 1e4)
    where = hubs.set_index("hub").reindex(out.index)
    top = out.trucks.nlargest(big).index
    far = pd.DataFrame(road_distance(where.lat.to_numpy(float), where.lon.to_numpy(float)), out.index, out.index)
    far = far.mask(np.eye(len(far), dtype=bool))
    out["remote"] = np.log1p(far[top].min(axis=1).clip(upper=3) * 1000)
    out["north"], out["east"] = where.lat.fillna(where.lat.median()), where.lon.fillna(where.lon.median())
    for name in ("trucks", "roads", "long"):
        out[name] = np.log2(out[name])
    return out[[t for t in TRAITS if t in out]]
