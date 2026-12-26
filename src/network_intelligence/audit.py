"""The network audit: how central a hub is, how much of the flow meets there, and how much of the SLA breach.

Three questions about every hub, in the terms a network planner uses:

    centrality          betweenness: how many of the fastest ways between two other hubs lead through it
    flow importance     PageRank on the trucks: where a parcel that follows the trucks at random spends its time
    breach share        its part of all minutes beyond the map's time, on the roads that begin or end there

They are also handed to the gradient boosting model, next to the Node2Vec embedding of the two hubs of a leg.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from . import network, settings

COLUMNS = ["centrality", "flow_importance", "breach_share", "breach_rate", "roads_in", "roads_out", "flow"]
SIDES = ("origin", "destination")


def hubs(legs: pd.DataFrame) -> pd.DataFrame:
    """One row per hub. `legs` must hold only what was known at the time: the training days, for the model."""
    apart = legs[legs.origin != legs.destination]
    g = network.graph(apart)
    out = pd.DataFrame(index=pd.Index(sorted(g.nodes), name="hub"))
    out["centrality"] = pd.Series(nx.betweenness_centrality(g, weight="total_min"))
    out["flow_importance"] = pd.Series(nx.pagerank(g, weight="trucks"))
    beyond = (apart.total_min - apart.map_min).clip(lower=0)
    breach = apart.total_min > settings.BREACH * apart.map_min
    ends = {"origin": apart.origin, "destination": apart.destination}
    minutes = sum(beyond.groupby(hub).sum().reindex(out.index).fillna(0) for hub in ends.values())
    trucks = sum(hub.value_counts().reindex(out.index).fillna(0) for hub in ends.values())
    out["breach_share"] = minutes / minutes.sum()
    out["breach_rate"] = sum(breach.groupby(hub).sum().reindex(out.index).fillna(0) for hub in ends.values()) / trucks
    out["roads_in"], out["roads_out"] = pd.Series(dict(g.in_degree())), pd.Series(dict(g.out_degree()))
    out["flow"] = trucks
    return out[COLUMNS]


def embedding(z: pd.DataFrame, size: int = 32) -> pd.DataFrame:
    """The Node2Vec vectors of all starts, turned into `size` numbers per hub that a tree can split on.

    Every start of Node2Vec has its own, arbitrary axes. Principal components of all starts together keep exactly
    what they agree on, the similarities between hubs.
    """
    u, s, _ = np.linalg.svd(z.to_numpy() - z.to_numpy().mean(axis=0), full_matrices=False)
    size = min(size, len(s))
    return pd.DataFrame(u[:, :size] * s[:size], z.index, [f"n2v_{i + 1}" for i in range(size)])


def attach(table: pd.DataFrame, legs: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    """The facts about both hubs of every leg, beside the model's table. A hub nobody has seen yet stays empty."""
    sides = [facts.reindex(legs[side]).add_prefix(f"{side}_").set_index(table.index) for side in SIDES]
    return pd.concat([table, *sides], axis=1)
