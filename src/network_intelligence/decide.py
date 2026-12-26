"""From a forecast to a decision: which few hubs are worth repairing first?

What is repaired. Trucks stand still for a third of their time, but a big sorting hub can't be as quick as a village
depot. A fair standard for a hub is what the best quarter of its look-alikes achieves, and look-alikes are the hubs
nearest to it in Node2Vec space. A repair closes part of the gap to that standard (half of it, unless you say else).

What it is worth. Let trip t have been L_t minutes past its promise, and let repairing hub h save it g_th minutes:

    choose x in {0,1}^H     to minimise     c * sum_t w_t * max(0, L_t - sum_h g_th x_h)  +  sum_h r_h x_h
    subject to              sum_h x_h <= K

w_t is more than 1, because a late truck is also late for the parcels that have to change trucks where it ends.
With a new variable l_t for the late minutes that remain, this is a mixed-integer linear programme.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack

from . import settings
from .kriging import Smooth, company_distance

SIDES = {"wait_min": "origin", "unload_min": "destination"}


# ---------------------------------------------------------------- 1. where the late minutes come from
def blame(legs: pd.DataFrame, late: pd.Series, usual: pd.DataFrame) -> pd.DataFrame:
    """Shares out each trip's late minutes over its hubs and roads, so that every minute is counted once.

    late    minutes past the promise, per trip
    usual   what waiting, driving and unloading usually take on each corridor
    A trip's late minutes go to its parts in proportion to how much longer than usual each of them took.
    """
    d = legs[legs.trip_id.isin(late.index)]
    normal = usual.reindex(pd.MultiIndex.from_frame(d[["origin", "destination"]]))
    parts = ["wait_min", "drive_min", "unload_min"]
    over = np.maximum(d[parts].to_numpy() - normal[parts].to_numpy(), 0)
    over = np.nan_to_num(over)
    whole = pd.Series(over.sum(1), d.trip_id.to_numpy()).groupby(level=0).transform("sum").to_numpy()
    share = np.divide(over, whole[:, None], out=np.zeros_like(over), where=whole[:, None] > 0)
    minutes = share * d.trip_id.map(late).to_numpy()[:, None]
    return pd.concat([
        pd.DataFrame({"where": d.origin.to_numpy(), "kind": "waiting to leave", "late_min": minutes[:, 0]}),
        pd.DataFrame({"where": d.destination.to_numpy(), "kind": "unloading", "late_min": minutes[:, 2]}),
        pd.DataFrame({"where": (d.origin + " > " + d.destination).to_numpy(), "kind": "road", "late_min": minutes[:, 1]}),
    ]).groupby(["where", "kind"], as_index=False).late_min.sum()  # fmt: skip


# ---------------------------------------------------------------- 2. what a repair would achieve
def standard(legs: pd.DataFrame, z: pd.DataFrame, enough: int = settings.ENOUGH_TRUCKS, alike: int = 15,
             best: float = 0.25) -> pd.DataFrame:  # fmt: skip
    """How much longer trucks stand at each big hub than at the best quarter of its look-alikes (in logs).

    Hour, kind of truck and length of the road are taken out first: a hub isn't blamed for its night trucks.
    """
    out = {}
    counts = legs.origin.value_counts()
    big = [h for h in counts[counts >= enough].index if h in z.index]
    far = pd.DataFrame(company_distance(z.loc[big].to_numpy()), big, big)
    for column, side in SIDES.items():
        y = np.log1p(legs[column]).to_numpy()
        habit = pd.Series(y - Smooth().fit(legs, y).predict(legs)).groupby(legs[side].to_numpy()).agg(["mean", "size"])
        habit = (habit["mean"] * habit["size"] / (habit["size"] + 5)).reindex(big)  # few trucks: closer to average
        peers = {h: habit[far.loc[h].drop(h).nsmallest(alike).index].quantile(best) for h in big}
        out[column] = (habit - pd.Series(peers)).clip(lower=0).fillna(0)
    return pd.DataFrame(out).assign(trucks=counts.reindex(big)).rename_axis("hub")


def saved(legs: pd.DataFrame, gap: pd.DataFrame, part: float = 0.5) -> pd.DataFrame:
    """Minutes each leg would save at its origin and at its destination if those hubs were repaired."""
    cut = 1 - np.exp(-part * gap)
    return pd.DataFrame({
        column: (legs[column] * legs[side].map(cut[column]).fillna(0.0)) for column, side in SIDES.items()
    })  # fmt: skip


@dataclass
class Repairs:
    """Late trips, and the minutes each hub's repair would take off them."""

    hubs: list[str]
    trips: list[str]
    late: np.ndarray  # minutes past the promise, per trip
    weight: np.ndarray  # what a late minute of this trip counts for
    gain: csr_matrix  # trips x hubs, minutes

    @classmethod
    def of(cls, legs: pd.DataFrame, late: pd.Series, gap: pd.DataFrame, part: float = 0.5,
           weight: pd.Series | None = None) -> Repairs:  # fmt: skip
        """`late`: minutes past the promise of every trip (zero or less if it was kept)."""
        late = late[late > 0]
        d = legs[legs.trip_id.isin(late.index)]
        minutes = saved(d, gap, part)
        hubs, trips = list(gap.index), list(late.index)
        row, at = pd.Index(trips).get_indexer(d.trip_id), pd.Index(hubs)
        gain = csr_matrix((len(trips), len(hubs)))
        for column, side in SIDES.items():
            col = at.get_indexer(d[side])
            ok = col >= 0
            gain = gain + coo_matrix((minutes[column].to_numpy()[ok], (row[ok], col[ok])), shape=gain.shape).tocsr()
        w = np.ones(len(trips)) if weight is None else weight.reindex(trips).fillna(1.0).to_numpy()
        return cls(hubs, trips, late.to_numpy(float), w, gain)

    def left(self, chosen) -> np.ndarray:
        """Late minutes that remain in every trip once these hubs are repaired."""
        return np.maximum(0.0, self.late - self.gain @ np.isin(self.hubs, list(chosen)).astype(float))

    def result(self, chosen) -> dict[str, float]:
        left = self.left(chosen)
        return {
            "late trips avoided (%)": float(100 * (left <= 0).mean()),
            "late minutes avoided (%)": float(100 * (1 - left.sum() / self.late.sum())),
            "late trips": int((left > 0).sum()),
        }


def choose(
    p: Repairs, at_most: int, repair_cost=0.0, late_cost: float = 1.0, seconds: float = 30
) -> tuple[list[str], float]:
    """The best plan and the proven gap to a better one (0: there is none). Solved with HiGHS."""
    n, hubs = p.gain.shape
    cost = np.broadcast_to(np.asarray(repair_cost, float), hubs)
    enough = LinearConstraint(hstack([p.gain, coo_matrix((np.ones(n), (range(n), range(n))))]).tocsr(), lb=p.late)
    few = LinearConstraint(np.r_[np.ones(hubs), np.zeros(n)][None, :], ub=at_most)
    answer = milp(
        np.r_[cost, late_cost * p.weight],
        integrality=np.r_[np.ones(hubs), np.zeros(n)],
        bounds=(0, np.r_[np.ones(hubs), np.full(n, np.inf)]),
        constraints=[enough, few],
        options={"time_limit": seconds, "mip_rel_gap": 1e-4},
    )
    if answer.x is None:
        raise RuntimeError(f"No plan found: {answer.message}")
    return [h for h, x in zip(p.hubs, answer.x[:hubs], strict=True) if x > 0.5], float(answer.mip_gap or 0.0)
