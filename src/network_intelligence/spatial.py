"""Spatial econometrics on the network: how slowness and lateness are shared between hubs, and what a shock becomes.

Three steps, each with its own question.

    Moran's I     Do slow hubs sit next to slow hubs?              I = (n / sum w) * z'Wz / z'z
    SAR           How much of a neighbour's slowness is shared?    y = rho W y + X b + e
    dynamic SAR   What does tonight do to the other hubs and to tomorrow?

                  y_t = rho W y_t + phi y_{t-1} + eta W y_{t-1} + night_t + e_t

W says who is whose neighbour, and its rows add up to one. In space it would be a map. Here it can be the trucks that
arrive, the kilometres, or the distance in Node2Vec space, and the likelihood says which of them describes the data.

The impulse response follows from the last equation. One minute of delay at hub k tonight is, h nights later and at hub i,

    IRF_ik(h) = [ Phi^h (I - rho W)^-1 ]_ik,        Phi = (I - rho W)^-1 (phi I + eta W)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

from . import critical_path


# ---------------------------------------------------------------- who is whose neighbour
def rows_to_one(w: np.ndarray) -> np.ndarray:
    total = w.sum(1, keepdims=True)
    return np.divide(w, total, out=np.zeros_like(w, dtype=float), where=total > 0)


def by_trucks(legs: pd.DataFrame, hubs: list[str]) -> np.ndarray:
    """Row i: the share of hub i's arriving trucks that came from each other hub."""
    at = pd.Series(range(len(hubs)), hubs)
    d = legs[legs.origin.isin(at.index) & legs.destination.isin(at.index) & (legs.origin != legs.destination)]
    w = np.zeros((len(hubs), len(hubs)))
    np.add.at(w, (at[d.destination].to_numpy(), at[d.origin].to_numpy()), 1.0)
    return rows_to_one(w)


def reversed_(legs: pd.DataFrame, hubs: list[str]) -> np.ndarray:
    """The same with the arrows turned round: the hubs a hub sends to. A delay shouldn't travel against the trucks."""
    return by_trucks(legs.rename(columns={"origin": "destination", "destination": "origin"}), hubs)


def by_nearness(distance: np.ndarray, k: int = 8) -> np.ndarray:
    """Row i: its k nearest hubs, all alike. `distance` may be kilometres or Node2Vec."""
    d = np.array(distance, float)
    np.fill_diagonal(d, np.inf)
    w = np.zeros_like(d)
    near = np.argpartition(d, k, axis=1)[:, :k]
    np.put_along_axis(w, near, 1.0, axis=1)
    return rows_to_one(w)


# ---------------------------------------------------------------- 1. Moran's I
def moran(y: np.ndarray, w: np.ndarray, draws: int = 999, seed: int = 0) -> tuple[float, float]:
    """The statistic, and the chance of one as large if the hubs were shuffled over the network."""
    z = np.asarray(y, float) - np.mean(y)
    size = len(z) / w.sum() / (z @ z)
    real = size * (z @ w @ z)
    rng = np.random.default_rng(seed)
    many = np.array([rng.permutation(z) for _ in range(draws)])
    luck = size * np.einsum("ij,ij->i", many @ w, many)
    return float(real), float((1 + (luck >= real).sum()) / (draws + 1))


def local(y: np.ndarray, w: np.ndarray, draws: int = 20_000, seed: int = 0, false: float = 0.05) -> pd.DataFrame:
    """Local Moran's I (Anselin, 1995): which hubs lie in a slow region, and which in a quick one?

        I_i = z_i * sum_j w_ij z_j        with z in standard deviations

    Every hub is compared with random neighbours in place of its own. Among so many hubs some look special by luck, so
    Benjamini and Hochberg's rule keeps the share of false alarms under `false`. kind: slow, quick, odd, or nothing.
    """
    z = (np.asarray(y, float) - np.mean(y)) / np.std(y)
    lag, rng, n = w @ z, np.random.default_rng(seed), len(z)
    beyond = np.zeros(n)
    size = np.abs(lag)[:, None] - 1e-12
    for start in range(0, draws, 1000):
        many = np.tile(z[:, None], min(1000, draws - start))
        beyond += (np.abs(w @ rng.permuted(many, axis=0)) >= size).sum(1)
    p = (1 + beyond) / (draws + 1)  # among a thousand hubs only a small p counts, so this takes many draws
    order = np.argsort(p)
    fine = np.flatnonzero(p[order] <= false * np.arange(1, n + 1) / n)
    sure = np.zeros(n, bool)
    sure[order[: fine[-1] + 1 if len(fine) else 0]] = True
    kind = np.select([~sure, (z > 0) & (lag > 0), (z < 0) & (lag < 0)], ["nothing", "slow", "quick"], "odd")
    return pd.DataFrame({"i": z * lag, "around": lag, "p": p, "kind": kind})


def lagrange(y: np.ndarray, x: np.ndarray, w: np.ndarray) -> dict[str, tuple[float, float]]:
    """Is it a lag (hubs infect each other) or only the errors (hubs share something we don't see)?

    Anselin's robust Lagrange multiplier tests: each is corrected for the presence of the other.
    Returns the statistic (chi-squared, one degree of freedom) and its p-value.
    """
    y, x = np.asarray(y, float), np.column_stack([x, np.ones(len(y))])
    solve = np.linalg.pinv(x)
    b = solve @ y
    e = y - x @ b
    s2 = e @ e / len(y)
    t = float((w * w).sum() + (w * w.T).sum())  # trace of (W + W')W
    wxb = w @ x @ b
    d = float((wxb - x @ (solve @ wxb)) @ wxb / s2 + t)
    lag, error = e @ w @ y / s2, e @ w @ e / s2
    tests = {"lag": (lag - error) ** 2 / (d - t), "error": (error - t / d * lag) ** 2 / (t * (1 - t / d))}
    return {k: (float(v), float(chi2.sf(v, 1))) for k, v in tests.items()}


# ---------------------------------------------------------------- 2 and 3. maximum likelihood
@dataclass
class Fit:
    rho: float
    se: float
    coef: np.ndarray  # of the columns of x
    coef_se: np.ndarray
    loglik: float
    nothing: float  # the likelihood without any neighbours (rho = 0)
    sigma: float
    w: np.ndarray

    @property
    def total(self) -> float:
        """What one minute becomes once every echo between neighbours has died down: 1 / (1 - rho)."""
        return 1 / (1 - self.rho)

    def effects(self, k: int) -> tuple[float, float]:
        """LeSage and Pace: what one step more of trait k does at home, and in all other hubs together."""
        inverse = np.linalg.inv(np.eye(len(self.w)) - self.rho * self.w)
        home = np.trace(inverse) / len(self.w)
        return float(self.coef[k] * home), float(self.coef[k] * (inverse.sum() / len(self.w) - home))


def _maximum(y: np.ndarray, wy: np.ndarray, x: np.ndarray, w: np.ndarray, times: int) -> Fit:
    """y = rho wy + x b + e. Least squares would be biased, because y is on both sides. The likelihood corrects this
    with times * ln|I - rho W|, which costs nothing once the eigenvalues of W are known (Ord, 1975)."""
    n = len(y)
    solve = np.linalg.pinv(x)
    e0, e1 = y - x @ (solve @ y), wy - x @ (solve @ wy)
    eigen = np.linalg.eigvals(w)

    def loglik(rho: float) -> float:
        e = e0 - rho * e1
        return float(times * np.log(np.abs(1 - rho * eigen)).sum() - n / 2 * (np.log(2 * np.pi * (e @ e) / n) + 1))

    rho = float(
        minimize_scalar(lambda r: -loglik(r), bounds=(-0.99, 0.99), method="bounded", options={"xatol": 1e-7}).x
    )
    h = 1e-3  # the curvature of the likelihood gives the standard error
    se = float((-(loglik(rho + h) - 2 * loglik(rho) + loglik(rho - h)) / h**2) ** -0.5)
    e = e0 - rho * e1
    sigma2 = e @ e / n
    b = solve @ (y - rho * wy)
    spread = np.sqrt(np.diag(np.linalg.pinv(x.T @ x)) * sigma2 + (solve @ wy) ** 2 * se**2)
    return Fit(rho, se, b, spread, loglik(rho), loglik(0.0), float(np.sqrt(sigma2)), w)


def sar(y: np.ndarray, x: np.ndarray, w: np.ndarray) -> Fit:
    """One value per hub. A constant is added; `coef` belongs to the columns of x."""
    y = np.asarray(y, float)
    fit = _maximum(y, w @ y, np.column_stack([x, np.ones(len(y))]), w, 1)
    fit.coef, fit.coef_se = fit.coef[:-1], fit.coef_se[:-1]
    return fit


@dataclass
class Echo:
    """The dynamic model, and what follows from it."""

    fit: Fit
    hubs: list[str]

    @property
    def rho(self) -> float:
        return self.fit.rho

    @property
    def phi(self) -> float:
        return float(self.fit.coef[0])

    @property
    def eta(self) -> float:
        return float(self.fit.coef[1])

    def like(self, rng: np.random.Generator) -> Echo:
        """Another model that the data would find about as believable: rho and the rest drawn from their uncertainty."""
        rho = self.fit.rho + rng.normal() * self.fit.se
        coef = self.fit.coef + rng.normal(size=len(self.fit.coef)) * self.fit.coef_se
        return Echo(replace(self.fit, rho=rho, coef=coef), self.hubs)

    def response(self, nights: int = 6, shock: np.ndarray | None = None) -> np.ndarray:
        """IRF: nights x hubs x hubs, or nights x hubs if a `shock` (minutes per hub) is given."""
        one = np.eye(len(self.hubs))
        inverse = np.linalg.inv(one - self.rho * self.fit.w)
        step = inverse @ (self.phi * one + self.eta * self.fit.w)
        out = [inverse if shock is None else inverse @ shock]
        for _ in range(nights):
            out.append(step @ out[-1])
        return np.array(out)

    def multiplier(self, weight: np.ndarray | None = None) -> np.ndarray:
        """Minutes in the whole network, over all nights, for one minute at each hub (1: it stays at home and ends).

        With `weight`, the trucks each hub sends, both sides are counted in minutes of trucks and not of hubs.
        """
        n = len(self.hubs)
        left = (1 - self.phi) * np.eye(n) - (self.rho + self.eta) * self.fit.w
        return np.linalg.solve(left.T, np.ones(n) if weight is None else weight) / (1.0 if weight is None else weight)

    def shocks(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Takes the echoes out again: what each hub added itself every night, and what the whole night added."""
        y = table.to_numpy(float)
        new = y[:, 1:] - self.rho * (self.fit.w @ y[:, 1:]) - self.phi * y[:, :-1] - self.eta * (self.fit.w @ y[:, :-1])
        return new - new.mean(0), new.mean(0)

    def replay(self, table: pd.DataFrame, cut: pd.Series) -> pd.DataFrame:
        """The same nights again, had the hubs in `cut` made that share fewer late minutes of their own.

        Everything else stays: the other hubs' own shocks, the nights, the roads. This is a historical decomposition.
        """
        own, night = self.shocks(table)
        less = 1 - cut.reindex(table.index).fillna(0.0).to_numpy()[:, None]
        own = np.where(own > 0, own * less, own)
        one = np.eye(len(table))
        inverse = np.linalg.inv(one - self.rho * self.fit.w)
        carry = self.phi * one + self.eta * self.fit.w
        y = [table.to_numpy(float)[:, 0]]
        for t in range(own.shape[1]):
            y.append(inverse @ (carry @ y[-1] + night[t] + own[:, t]))
        return pd.DataFrame(np.column_stack(y), table.index, table.columns)


def nights(legs: pd.DataFrame, usual: pd.DataFrame, seen: float = 0.7, cap: float = 240.0,
           hubs: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """How late trucks left each hub, night by night, in minutes against their route's usual clock, and how many left.

    A night runs from noon to noon. Only hubs that sent trucks on most nights (`seen`) are kept, or those in `hubs`.
    On a night without a truck a hub hands nothing on, so the gap counts as zero.
    """
    late = critical_path.lateness(legs, usual)
    night = (late.departed_at - pd.Timedelta(hours=12)).dt.normalize()
    each = late.late_departed.clip(-cap, cap).groupby([late.origin, night])
    table, trucks = each.mean().unstack(), each.size().unstack().fillna(0.0)
    table = table.loc[:, table.notna().sum() >= 0.5 * table.notna().sum().median()]  # not the edges of the file
    table = table.reindex(hubs) if hubs is not None else table[table.notna().mean(axis=1) >= seen]
    return table.fillna(0.0), trucks.reindex(index=table.index, columns=table.columns).fillna(0.0)


def waits(legs: pd.DataFrame, usual: pd.DataFrame, windows, cap: float = 240.0) -> pd.DataFrame:
    """Do hubs hold a truck back for others that arrive late?

    Only trucks that begin their trip here are asked, so they can't be late themselves. Their lateness is set against
    the lateness of the trucks that were due in a window (minutes) around their usual departure. A truck can only wait
    for those due before it. Those due after it can't be a cause, and show how much is mere bad weather.
    What a night and a hub have in common is taken out. One row per window: slope, standard error, trucks.
    """
    late = critical_path.lateness(legs, usual)
    hour = lambda t, by: (t - pd.Timestamp("2018-01-01")) / pd.Timedelta(minutes=1) - by  # noqa: E731
    first = late[late.leg_no == 1]
    leaves = pd.DataFrame({
        "hub": first.origin, "night": (first.departed_at - pd.Timedelta(hours=12)).dt.normalize(),
        "due": hour(first.departed_at, first.late_departed), "y": first.late_departed.clip(-cap, cap),
    })  # fmt: skip
    comes = pd.DataFrame({
        "hub": late.destination, "due": hour(late.ended_at, late.late_ended), "x": late.late_ended.clip(-cap, cap)
    }).sort_values("due")  # fmt: skip
    boards = {h: (c.due.to_numpy(), np.r_[0.0, c.x.cumsum()]) for h, c in comes.groupby("hub")}
    rows = {}
    for low, high in windows:
        parts = []
        for hub, d in leaves[leaves.hub.isin(list(boards))].groupby("hub"):
            due, total = boards[hub]
            a, b = np.searchsorted(due, d.due + low), np.searchsorted(due, d.due + high)
            parts.append(d.assign(x=(total[b] - total[a]) / np.where(b > a, b - a, np.nan)).dropna())
        d = pd.concat(parts)
        if d.empty:
            rows[(low, high)] = {"slope": np.nan, "se": np.nan, "trucks": 0}
            continue
        for c in ("y", "x"):
            d[c] -= d.groupby("night")[c].transform("mean")
            d[c] -= d.groupby("hub")[c].transform("mean")
        slope = d.x @ d.y / (d.x @ d.x)
        cluster = ((d.y - slope * d.x) * d.x).groupby([d.hub, d.night]).sum()
        rows[(low, high)] = {
            "slope": slope, "se": np.sqrt((cluster**2).sum()) / (d.x @ d.x), "trucks": len(d)
        }  # fmt: skip
    return pd.DataFrame(rows).T


def both_ways(table: pd.DataFrame, up: np.ndarray, down: np.ndarray) -> tuple[float, float]:
    """rho for the hubs that send trucks here and for those that get trucks from here, in one model."""
    y = table.to_numpy(float)
    y = y - y.mean(0)
    now, before = y[:, 1:], y[:, :-1]
    x = np.column_stack([(c - c.mean(0)).T.ravel() for c in (before, up @ before, down @ before)])
    solve = np.linalg.pinv(x)
    left = []
    for c in (now, up @ now, down @ now):
        v = (c - c.mean(0)).T.ravel()
        left.append(v - x @ (solve @ v))
    one = np.eye(len(y))

    def cost(r) -> float:
        sign, size = np.linalg.slogdet(one - r[0] * up - r[1] * down)
        e = left[0] - r[0] * left[1] - r[1] * left[2]
        return 1e9 if sign <= 0 or abs(r[0]) + abs(r[1]) >= 1 else len(e) / 2 * np.log(e @ e) - now.shape[1] * size

    best = minimize(cost, [0.3, 0.1], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3})
    return float(best.x[0]), float(best.x[1])


def dynamic(table: pd.DataFrame, w: np.ndarray, own_habits: bool = False) -> Echo:
    """`table`: hubs x nights, as `nights` returns it. What all hubs share in a night (rain, a strike) is taken out."""
    y = table.to_numpy(float)
    y = y - y.mean(0)
    now, before = y[:, 1:], y[:, :-1]
    columns = [now, w @ now, before, w @ before]
    columns = [c - c.mean(0) - ((c.mean(1, keepdims=True) - c.mean()) if own_habits else 0) for c in columns]
    a, wa, b, wb = (c.T.ravel() for c in columns)
    return Echo(_maximum(a, wa, np.column_stack([b, wb]), w, now.shape[1]), list(table.index))
