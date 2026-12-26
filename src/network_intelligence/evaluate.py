"""How good is it, and compared with what? Baselines, error measures and rolling validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings


# ---------------------------------------------------------------- the simple rules a model has to beat
def map_rule(train: pd.DataFrame, legs: pd.DataFrame) -> np.ndarray:
    """The map's time, multiplied by how much slower the typical leg was."""
    return legs.map_min.to_numpy() * float((train.total_min / train.map_min).median())


def own_record(train: pd.DataFrame, legs: pd.DataFrame, features: pd.DataFrame) -> np.ndarray:
    """What this route usually takes, or else this road, or else the map rule: what a dispatcher would say."""
    usual = features.route_slowness.where(features.route_runs >= 3).fillna(features.corridor_slowness)
    usual = usual.fillna(np.log((train.total_min / train.map_min).median()))
    return legs.map_min.to_numpy() * np.exp(usual.to_numpy())


# ---------------------------------------------------------------- measures
def errors(actual, guess) -> dict[str, float]:
    actual, miss = np.asarray(actual), np.abs(np.asarray(guess) - np.asarray(actual))
    return {
        "mean error (min)": float(miss.mean()),
        "median error (min)": float(np.median(miss)),
        "error / total time (%)": float(100 * miss.sum() / actual.sum()),
        "within 15% (%)": float(100 * (miss <= 0.15 * actual).mean()),
    }


def difference(actual, ours, theirs, trip, draws: int = 1000) -> tuple[float, float, float]:
    """How many minutes better is ours, with a 95% interval. Whole trips are resampled: their legs go wrong together."""
    actual = np.asarray(actual)
    gain = np.abs(np.asarray(theirs) - actual) - np.abs(np.asarray(ours) - actual)
    total = pd.Series(gain).groupby(np.asarray(trip)).agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(settings.SEED).integers(0, len(total), (draws, len(total)))
    means = total[pick, 0].sum(1) / total[pick, 1].sum(1)
    return float(gain.mean()), *(float(v) for v in np.quantile(means, [0.025, 0.975]))


# ---------------------------------------------------------------- splits
def test_start(legs: pd.DataFrame) -> pd.Timestamp:
    return legs.started_at[legs.split == "test"].min().normalize()


def learnable(legs: pd.DataFrame) -> np.ndarray:
    """Training legs with a few days of history behind them, that had ended before the test week began."""
    first = legs.started_at.min().normalize() + pd.Timedelta(days=settings.WARM_UP_DAYS)
    return ((legs.split == "train") & (legs.started_at >= first) & (legs.ended_at < test_start(legs))).to_numpy()


def folds(legs: pd.DataFrame):
    """Walk forward through the training days: learn from the past, test on the next days.

    A leg may only be learned from if it had ended when the test days began.
    """
    can_learn = learnable(legs)
    for start in map(pd.Timestamp, settings.VALIDATION_STARTS):
        end = start + pd.Timedelta(days=settings.VALIDATION_DAYS)
        learn = can_learn & (legs.ended_at < start).to_numpy()
        test = can_learn & legs.started_at.between(start, end, inclusive="left").to_numpy()
        yield start, learn, test
