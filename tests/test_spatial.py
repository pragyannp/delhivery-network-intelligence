"""Spatial econometrics, on networks whose contagion we chose ourselves."""

import numpy as np
import pandas as pd
import pytest

from network_intelligence import spatial


@pytest.fixture(scope="module")
def w():
    r = np.random.default_rng(3)
    a = (r.random((150, 150)) < 0.04) * r.integers(1, 9, (150, 150)).astype(float)
    np.fill_diagonal(a, 0)
    a[a.sum(1) == 0, 0] = 1
    a[0, 0] = 0
    return spatial.rows_to_one(a)


@pytest.fixture(scope="module")
def lateness(w):
    """Sixty nights of a network with rho 0.5, phi 0.1 and eta 0.15."""
    r = np.random.default_rng(4)
    n = len(w)
    inverse = np.linalg.inv(np.eye(n) - 0.5 * w)
    y = [np.zeros(n)]
    for _ in range(80):
        y.append(inverse @ (0.1 * y[-1] + 0.15 * w @ y[-1] + r.normal(0, 3) + r.normal(0, 10, n)))
    return pd.DataFrame(np.column_stack(y[-60:]), [f"h{i}" for i in range(n)])


def test_moran_sees_a_pattern_and_only_a_pattern():
    n = 120
    ring = (np.roll(np.eye(n), 1, axis=0) + np.roll(np.eye(n), -1, axis=0)) / 2  # everyone has two neighbours
    wave = np.sin(2 * np.pi * 3 * np.arange(n) / n)
    value, chance = spatial.moran(wave, ring)
    assert value == pytest.approx(np.cos(2 * np.pi * 3 / n)) and chance == pytest.approx(0.001)  # known exactly
    many = [spatial.moran(np.random.default_rng(k).normal(size=n), ring, draws=99) for k in range(40)]
    assert np.mean([v for v, _ in many]) == pytest.approx(-1 / (n - 1), abs=0.03)
    assert np.mean([c < 0.1 for _, c in many]) < 0.3


def test_the_slow_region_is_found():
    n = 200
    line = np.zeros((n, n))
    for i in range(n):
        line[i, [j for j in range(i - 4, i + 5) if j != i and 0 <= j < n]] = 1
    y = np.random.default_rng(8).normal(size=n)
    y[50:75] += 4
    kind = spatial.local(y, spatial.rows_to_one(line)).kind
    assert (kind[52:73] == "slow").mean() > 0.9
    assert (np.r_[kind[:40], kind[90:]] == "slow").mean() < 0.05


def test_the_likelihood_finds_the_contagion_where_least_squares_does_not(w):
    r = np.random.default_rng(1)
    slopes, found = [], []
    for _ in range(20):
        x = r.normal(size=len(w))
        y = np.linalg.solve(np.eye(len(w)) - 0.4 * w, 2.0 + 1.5 * x + r.normal(size=len(w)))
        fit = spatial.sar(y, x[:, None], w)
        found.append(fit.rho)
        z = np.column_stack([w @ y, x, np.ones(len(w))])
        slopes.append(np.linalg.lstsq(z, y, rcond=None)[0][0])
    assert np.mean(found) == pytest.approx(0.4, abs=0.05)
    assert abs(np.mean(found) - 0.4) < abs(np.mean(slopes) - 0.4)
    assert fit.coef[0] == pytest.approx(1.5, abs=0.3)
    assert sum(fit.effects(0)) == pytest.approx(fit.coef[0] * fit.total)  # home and elsewhere add up to b / (1 - rho)


def test_the_tests_tell_contagion_from_shared_weather(w):
    r = np.random.default_rng(2)
    x, one = r.normal(size=len(w)), np.eye(len(w))
    lag = spatial.lagrange(np.linalg.solve(one - 0.6 * w, 3 * x + r.normal(size=len(w))), x[:, None], w)
    error = spatial.lagrange(3 * x + np.linalg.solve(one - 0.6 * w, r.normal(size=len(w))), x[:, None], w)
    assert lag["lag"][1] < 0.01 and lag["lag"][0] > lag["error"][0]
    assert error["error"][0] > error["lag"][0]


def test_the_dynamic_model_finds_its_three_numbers(w, lateness):
    echo = spatial.dynamic(lateness, w)
    assert echo.rho == pytest.approx(0.5, abs=3 * echo.fit.se)
    assert echo.phi == pytest.approx(0.1, abs=0.04)
    assert echo.eta == pytest.approx(0.15, abs=0.06)


def test_it_knows_which_way_the_trucks_go(w, lateness):
    up, down = spatial.both_ways(lateness, w, spatial.rows_to_one(w.T))
    assert up == pytest.approx(0.5, abs=0.06) and abs(down) < 0.06


def test_the_echo_adds_up_to_the_multiplier(w, lateness):
    echo = spatial.dynamic(lateness, w)
    assert np.allclose(echo.response(80).sum((0, 1)), echo.multiplier())
    shock = np.zeros(len(w))
    shock[7] = 60.0
    assert np.allclose(echo.response(5, shock), 60 * echo.response(5)[:, :, 7])
    trucks = np.arange(1.0, len(w) + 1)
    whole = (echo.response(80).sum(0) * trucks[:, None]).sum(0) / trucks
    assert np.allclose(whole, echo.multiplier(trucks))


def test_replaying_without_a_change_changes_nothing(w, lateness):
    echo = spatial.dynamic(lateness, w)
    assert np.allclose(echo.replay(lateness, pd.Series(dtype=float)), lateness)
    quiet = echo.replay(lateness, pd.Series({"h7": 1.0}))
    saved = np.maximum(lateness, 0).sum(axis=1) - np.maximum(quiet, 0).sum(axis=1)
    assert saved["h7"] > 0 and saved.drop("h7").sum() > 0


def test_trucks_that_wait_for_others_are_noticed():
    r = np.random.default_rng(6)
    rows = []
    for day in range(16):
        for hub in range(12):
            feeder = r.normal(0, 25)
            for name, start, late in (("in", 20 * 60, feeder), ("out", 24 * 60, 0.5 * feeder + r.normal(0, 5))):
                begin = pd.Timestamp("2018-09-12") + pd.Timedelta(minutes=1440 * day + start + late)
                here, there = (f"x{hub}", f"h{hub}") if name == "in" else (f"h{hub}", f"y{hub}")
                rows.append({"route_id": f"{name}{hub}", "origin": here, "destination": there, "leg_no": 1,
                             "started_at": begin, "departed_at": begin, "ended_at": begin + pd.Timedelta(hours=2),
                             "wait_min": 0.0})  # fmt: skip
    legs = pd.DataFrame(rows)
    from network_intelligence import critical_path

    found = spatial.waits(legs, critical_path.usual_clock(legs), [(-180, 0), (0, 180)])
    assert found.slope.iloc[0] == pytest.approx(0.5, abs=0.08) and len(found) == 2 and found.trucks.iloc[1] == 0
