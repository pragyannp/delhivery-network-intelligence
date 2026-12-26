"""How slow is a corridor? A statistical model that lets corridors learn from their look-alikes.

For leg l on corridor c = (i, j):

    ln(actual / map time) = f(map time) + g(hour) + truck type + ... + u_c + e_l          e ~ N(0, s2)

f and g are smooth curves (penalised splines). u_c, the corridor's own slowness, is a Gaussian process:

    cov(u_c, u_c') = a k(i,i') + b k(j,j') + d k(i,i') k(j,j') + (own quirks of hub i, hub j and corridor c)
    k(i,i') = exp(-distance(i,i') / reach)

This is kriging, except that the distance between two hubs is not measured on a map but in Node2Vec space:
two hubs are close if they keep the same company. A corridor with many runs trusts its own record. A corridor
with few runs, or none, leans on corridors between similar places. How much it leans is not chosen by hand,
it is what maximises the likelihood of the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, lapack
from scipy.optimize import minimize


# ---------------------------------------------------------------- the smooth part
def _spline(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Restricted cubic spline (straight beyond the last knots); Harrell's form without the constant."""
    cube = lambda v: np.maximum(v, 0.0) ** 3  # noqa: E731
    last, before, width = knots[-1], knots[-2], (knots[-1] - knots[0]) ** 2
    bends = [
        (
            cube(x - k)
            - cube(x - before) * (last - k) / (last - before)
            + cube(x - last) * (before - k) / (last - before)
        )
        / width
        for k in knots[:-2]
    ]
    return np.column_stack([x, *bends])


@dataclass
class Smooth:
    """The part every corridor shares: map time, hour of day, kind of truck, weekday, place in the trip."""

    penalty: float = 1.0
    knots: np.ndarray = field(default=None, repr=False)
    middle: np.ndarray = field(default=None, repr=False)
    spread: np.ndarray = field(default=None, repr=False)
    coef: np.ndarray = field(default=None, repr=False)

    def _columns(self, legs: pd.DataFrame) -> np.ndarray:
        hour = (legs.started_at.dt.hour + legs.started_at.dt.minute / 60).to_numpy() * 2 * np.pi / 24
        waves = [f(k * hour) for k in (1, 2, 3, 4) for f in (np.sin, np.cos)]
        ftl = (legs.truck_type == "FTL").to_numpy(float)
        size = np.log(legs.map_min.to_numpy())
        return np.column_stack([
            _spline(size, self.knots), *waves, *[ftl * w for w in waves[:4]], ftl, ftl * size,
            (legs.leg_no > 1).to_numpy(float), np.log(legs.legs_in_trip.to_numpy(float)),
            (legs.started_at.dt.dayofweek >= 5).to_numpy(float),
        ])  # fmt: skip

    def fit(self, legs: pd.DataFrame, y: np.ndarray) -> Smooth:
        self.knots = np.quantile(np.log(legs.map_min), [0.02, 0.15, 0.3, 0.5, 0.7, 0.85, 0.98])
        x = self._columns(legs)
        self.middle, self.spread = x.mean(0), x.std(0) + 1e-9
        x = np.column_stack([np.ones(len(x)), (x - self.middle) / self.spread])
        keep_small = np.diag(np.r_[0.0, np.full(x.shape[1] - 1, self.penalty)])
        self.coef = np.linalg.solve(x.T @ x + keep_small, x.T @ y)
        return self

    def predict(self, legs: pd.DataFrame) -> np.ndarray:
        x = (self._columns(legs) - self.middle) / self.spread
        return self.coef[0] + x @ self.coef[1:]


# ---------------------------------------------------------------- the corridor part
def company_distance(z: np.ndarray) -> np.ndarray:
    """1 - cosine similarity between Node2Vec vectors: 0 for the same company, 1 for nothing in common."""
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    return np.maximum(1 - z @ z.T, 0.0).astype(float)


def road_distance(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Straight-line distance between hubs, in units of 1,000 km. Unknown places are far from everything."""
    a, b = np.radians(lat)[:, None], np.radians(lon)[:, None]
    h = np.sin((a - a.T) / 2) ** 2 + np.cos(a) * np.cos(a.T) * np.sin((b - b.T) / 2) ** 2
    d = 2 * 6.371 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    d[~np.isfinite(d)] = 100.0
    np.fill_diagonal(d, 0.0)
    return d


class Kriging:
    """Corridor effects as a Gaussian process. `distances` holds one hubs x hubs matrix for every way of being near."""

    def __init__(self, distances: dict[str, np.ndarray]):
        self.distances = distances
        self.names = ["noise", "own corridor", "own origin", "own destination"]
        for view in distances:
            self.names += [f"{view}: {part}" for part in ("origin", "destination", "both", "reach")]

    def _prior(self, a: np.ndarray, b: np.ndarray, t: np.ndarray, slopes: bool = False):
        """Covariance between corridors a and b (rows of origin, destination) and, if asked, its derivatives."""
        if not slopes and len(a) > 300:  # the full table in slices: the same numbers for a fraction of the memory
            total = np.empty((len(a), len(b)))
            for at in range(0, len(a), 300):
                total[at : at + 300] = self._prior(a[at : at + 300], b, t)
            return total
        v = np.exp(t)
        same_origin, same_destination = a[:, :1] == b[:, 0], a[:, 1:] == b[:, 1]
        kept, total = [], np.zeros((len(a), len(b)))
        for part in (v[1] * (same_origin & same_destination), v[2] * same_origin, v[3] * same_destination):
            total += part
            kept += [part] if slopes else []
        for n, d in enumerate(self.distances.values()):
            i, j, both, reach = v[4 + 4 * n : 8 + 4 * n]
            far_i, far_j = d[np.ix_(a[:, 0], b[:, 0])] / reach, d[np.ix_(a[:, 1], b[:, 1])] / reach
            near_i, near_j = np.exp(-far_i), np.exp(-far_j)
            parts = [i * near_i, j * near_j, both * near_i * near_j]
            for part in parts:
                total += part
            if slopes:
                kept += [*parts, parts[0] * far_i + parts[1] * far_j + parts[2] * (far_i + far_j)]
        return (total, kept) if slopes else total

    def fit(self, corridors: np.ndarray, mean: np.ndarray, runs: np.ndarray, within: float, steps: int = 40,
            enough: int = 900) -> Kriging:  # fmt: skip
        """`mean` is the average leftover of each corridor, `runs` how many legs it is the average of.

        How far the corridors lean on each other is learnt from `enough` of them, the predictions then use all.
        """
        all_of_them = np.asarray(corridors), np.asarray(mean, float), np.asarray(runs, float)
        some = np.sort(np.random.default_rng(0).permutation(len(mean))[:enough])
        self.corridors, self.mean, self.runs = (x[some] for x in all_of_them)
        size = np.var(self.mean)
        start = [np.log(within), *np.log([size / 6] * 3)]
        for d in self.distances.values():
            start += [*np.log([size / 6] * 3), np.log(np.median(d[d > 1e-9]) / 2)]
        n = len(self.mean)

        def cost(t):
            k, slopes = self._prior(self.corridors, self.corridors, t, slopes=True)
            noise = np.exp(t[0]) / self.runs
            k[np.diag_indices(n)] += noise
            factor, bad = lapack.dpotrf(k, lower=1)
            if bad:
                return 1e10, np.zeros_like(t)
            weights = cho_solve((factor, True), self.mean)
            value = 0.5 * self.mean @ weights + np.log(np.diag(factor)).sum()
            inverse, _ = lapack.dpotri(factor, lower=1)
            inverse = np.tril(inverse) + np.tril(inverse, -1).T
            pull = inverse - np.outer(weights, weights)
            slope = np.array([0.5 * np.diag(pull) @ noise, *[0.5 * np.sum(pull * s) for s in slopes]])
            loose = 0.02 * (t - start)  # a weak pull towards the start keeps unneeded parts from running off to zero
            return value + 0.01 * np.sum((t - start) ** 2), slope + loose

        found = minimize(cost, start, jac=True, method="L-BFGS-B", bounds=[(s - 9, s + 5) for s in start],
                         options={"maxiter": steps})  # fmt: skip
        self.evidence = -found.fun
        return self.remember(found.x, *all_of_them)

    def remember(self, t: np.ndarray, corridors: np.ndarray, mean: np.ndarray, runs: np.ndarray) -> Kriging:
        """Take in the corridors' averages, given how far they lean on each other (`t`, in logs)."""
        self.t, self.corridors, self.mean, self.runs = t, corridors, mean, runs
        n = len(mean)
        k = self._prior(corridors, corridors, t)
        k[np.diag_indices(n)] += np.exp(t[0]) / runs
        self.factor = cho_factor(k, lower=True, overwrite_a=True)
        self.weights = cho_solve(self.factor, mean)
        return self

    def predict(self, corridors: np.ndarray, spread: bool = False):
        """Expected slowness of any corridor, driven or not, and how unsure the model is about it."""
        corridors = np.asarray(corridors)
        k = self._prior(corridors, self.corridors, self.t)
        mean = k @ self.weights
        if not spread:
            return mean
        own = np.exp(self.t[1:4]).sum() + sum(
            np.exp(self.t[4 + 4 * n : 7 + 4 * n]).sum() for n in range(len(self.distances))
        )
        return mean, np.sqrt(np.maximum(own - np.einsum("ij,ji->i", k, cho_solve(self.factor, k.T)), 1e-9))

    def parts(self) -> pd.Series:
        return pd.Series(np.exp(self.t), self.names)
