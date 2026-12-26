"""The exam for the embedding: hide corridors, then ask how slow they are.

A corridor is hidden in both directions, from the walks and from the answers, so nothing about it can leak.
Both of its hubs keep at least one other corridor, otherwise there would be nothing to learn them from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .kriging import Kriging, Smooth, company_distance


def hide(legs: pd.DataFrame, folds: int, seed: int) -> pd.Series:
    """For every leg the fold in which its corridor is hidden, or -1 if it can never be."""
    pair = pd.Series(
        [f"{min(a, b)}|{max(a, b)}" for a, b in zip(legs.origin, legs.destination, strict=True)], legs.index
    )
    pairs = np.array(sorted(pair.unique()))
    np.random.default_rng(seed).shuffle(pairs)
    links = pd.Series([h for p in pairs for h in p.split("|")]).value_counts().to_dict()
    left = [dict(links) for _ in range(folds)]
    where, size = {}, [0] * folds
    for p in pairs:
        a, b = p.split("|")
        where[p] = -1
        for f in np.argsort(size):
            if a != b and left[f][a] > 1 and left[f][b] > 1:
                left[f][a] -= 1
                left[f][b] -= 1
                size[f] += 1
                where[p] = int(f)
                break
    return pair.map(where)


def corridor_means(legs: pd.DataFrame, leftover: np.ndarray, index: pd.Series):
    """Corridors as pairs of hub numbers, their average leftover, their runs, and the spread within a corridor."""
    table = (
        legs.assign(left=leftover).groupby(["origin", "destination"]).left.agg(["mean", "size", "var"]).reset_index()
    )
    pairs = np.column_stack([index[table.origin], index[table.destination]])
    many = table["size"] > 1
    within = float((table["var"] * (table["size"] - 1))[many].sum() / (table["size"] - 1)[many].sum())
    return pairs, table["mean"].to_numpy(), table["size"].to_numpy(), within


def slowness(legs: pd.DataFrame) -> np.ndarray:
    return np.log(legs.total_min / legs.map_min).to_numpy()


def ask(shown: pd.DataFrame, hidden: pd.DataFrame, hubs: list[str], distances: dict, steps: int = 25) -> dict:
    """Learn from the corridors shown, predict the hidden ones, and mark the answers."""
    index = pd.Series(range(len(hubs)), hubs)
    smooth = Smooth().fit(shown, slowness(shown))
    pairs, mean, runs, within = corridor_means(shown, slowness(shown) - smooth.predict(shown), index)
    model = Kriging(distances).fit(pairs, mean, runs, within, steps)
    asked, truth, times, _ = corridor_means(hidden, slowness(hidden) - smooth.predict(hidden), index)
    guess = model.predict(asked)
    weight = 1 / (np.var(mean) / 2 + within / times)  # a corridor seen once is a less certain truth
    by_leg = pd.Series(guess, pd.MultiIndex.from_arrays(asked.T))
    at = pd.MultiIndex.from_arrays([index[hidden.origin].to_numpy(), index[hidden.destination].to_numpy()])
    base = smooth.predict(hidden)
    minutes = lambda extra: np.abs(np.exp(base + extra) * hidden.map_min - hidden.total_min).mean()  # noqa: E731
    return {
        "explained": float(1 - np.sum(weight * (truth - guess) ** 2) / np.sum(weight * truth**2)),
        "mae": float(minutes(by_leg.reindex(at).to_numpy())),
        "mae_without": float(minutes(0.0)),
        "evidence": float(model.evidence),
        "corridors": len(truth),
        "legs": len(hidden),
    }


def link_auc(z: np.ndarray, hubs: list[str], shown: pd.DataFrame, hidden: pd.DataFrame, seed: int = 0) -> float:
    """Can the vectors tell a hidden, real corridor from two hubs that nobody drives between?"""
    index = pd.Series(range(len(hubs)), hubs)
    edges = lambda t: set(zip(index[t.origin], index[t.destination], strict=True))  # noqa: E731
    real = np.array(sorted(edges(hidden)))
    known = edges(shown) | edges(hidden)
    random = np.random.default_rng(seed)
    fake = np.column_stack([random.permutation(np.tile(real[:, 0], 10)), random.permutation(np.tile(real[:, 1], 10))])
    fake = np.array([f for f in fake if f[0] != f[1] and tuple(f) not in known and (f[1], f[0]) not in known])
    score = lambda e: np.sum(z[e[:, 0]] * z[e[:, 1]], axis=1)  # noqa: E731
    return float(roc_auc_score(np.r_[np.ones(len(real)), np.zeros(len(fake))], np.r_[score(real), score(fake)]))


def distances_for(z: pd.DataFrame, hubs: list[str]) -> dict:
    return {"company": company_distance(z.reindex(hubs).to_numpy())}
