"""LIME, in the space Node2Vec made: why does the model think that of this hub?

A boosted model over 41 facts can't be read, and neither can a Node2Vec vector: coordinate 17 of 640 means nothing.
LIME's idea (Ribeiro, Singh and Guestrin, 2016) is to ask the black box about many points near the one we care about
and to fit a small honest model to its answers, in which near points count more:

    minimise over w     sum_m  pi(m) * ( f(m) - w'x(m) )^2  +  penalty(w),          pi(m) = exp( -d(h, m)^2 / r^2 )

The usual way to get near points is to add noise. In an embedding that makes points where no hub could ever be. So the
neighbours here are real: hub h is replaced by hub m, all else equal, and d(h, m) is their distance in Node2Vec space.
What x(m) says about a hub is something people can read: its trucks per day, its roads, when its trucks leave.

    place()    explains a hub:   its look-alikes, and which traits make the model expect a long or a short stay
    leg()      explains a leg:   how many minutes each group of facts adds to the map's time
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import lars_path


@dataclass
class Why:
    says: float  # what the black box answers
    usual: float  # what it answers on average around here
    adds: pd.Series  # what each fact adds to that
    fidelity: float  # share of the black box's local behaviour that the small model reproduces (1 is all of it)
    near: pd.Series | None = None  # the look-alikes and how close they are


def _small_model(x: np.ndarray, y: np.ndarray, weight: np.ndarray, keep: int, ridge: float = 1e-2):
    """Weighted least squares on the `keep` most useful columns, chosen by the lasso path."""
    w = weight / weight.sum()
    middle, level = w @ x, w @ y
    scale = np.sqrt(w @ (x - middle) ** 2) + 1e-12
    a, b = (x - middle) / scale * np.sqrt(w)[:, None], (y - level) * np.sqrt(w)
    keep = min(keep, x.shape[1])
    _, _, path = lars_path(a, b, method="lasso")
    size = (np.abs(path) > 1e-12).sum(0)
    fits = np.flatnonzero(size <= keep)
    chosen = np.flatnonzero(np.abs(path[:, fits[-1]]) > 1e-12)
    coef = np.zeros(x.shape[1])
    if len(chosen):
        s = a[:, chosen]
        coef[chosen] = np.linalg.solve(s.T @ s + ridge * np.eye(len(chosen)), s.T @ b)
    left = b - a @ coef
    return level, middle, coef / scale, float(1 - left @ left / max(b @ b, 1e-12))


def place(answer: Callable[[list[str]], np.ndarray], hub: str, distance: pd.Series, traits: pd.DataFrame,
          near: int = 120, keep: int = 5, reach: int = 25) -> Why:  # fmt: skip
    """`answer(hubs)`: what the black box says if the truck stood at each of these hubs instead.

    distance   from `hub` to every other hub in Node2Vec space
    traits     one row per hub, readable columns
    reach      the neighbour at which the weight has fallen to 1/e
    """
    others = distance.drop(hub, errors="ignore")
    others = others[others.index.isin(traits.index)].nsmallest(near)
    asked = [hub, *others.index]
    d = np.r_[0.0, others.to_numpy()]
    weight = np.exp(-((d / max(others.iloc[min(reach, len(others)) - 1], 1e-9)) ** 2))
    y, x = np.asarray(answer(asked), float), traits.loc[asked].to_numpy(float)
    level, middle, coef, fidelity = _small_model(x, y, weight, keep)
    adds = pd.Series(coef * (x[0] - middle), traits.columns)
    adds = adds[coef != 0].sort_values(key=np.abs, ascending=False)
    return Why(float(y[0]), float(level), adds, fidelity, 1 - others)


def leg(answer: Callable[[pd.DataFrame], np.ndarray], facts: pd.DataFrame, typical: pd.DataFrame,
        groups: dict[str, list[str]], borrowed: int = 200, reach: float = 0.5, seed: int = 0) -> Why:  # fmt: skip
    """`facts`: one row, the leg. `typical`: other legs, which lend their facts where the leg's own are hidden.

    With a handful of groups there is no need to sample: every combination of shown and hidden groups is asked,
    each with the same `borrowed` typical legs, and the answers are averaged. So the luck of the draw stays small.
    """
    names = list(groups)
    shown = np.array(list(product([True, False], repeat=len(names))))
    lent = typical.sample(borrowed, random_state=seed, replace=len(typical) < borrowed)
    table = pd.concat([lent] * len(shown), ignore_index=True)
    own = facts.iloc[0]
    for k, name in enumerate(names):
        rows = np.repeat(shown[:, k], borrowed)
        for column in groups[name]:
            theirs = table[column].to_numpy(float, na_value=np.nan)
            table[column] = np.where(rows, np.nan if pd.isna(own[column]) else float(own[column]), theirs)
    y = np.asarray(answer(table), float).reshape(len(shown), borrowed).mean(1)
    weight = np.exp(-(((~shown).mean(1) / reach) ** 2))
    level, middle, coef, fidelity = _small_model(shown.astype(float), y, weight, len(names))
    nothing = float(level - middle @ coef)  # what is expected before anything is known
    return Why(float(y[0]), nothing, pd.Series(coef, names).sort_values(key=np.abs, ascending=False), fidelity)
