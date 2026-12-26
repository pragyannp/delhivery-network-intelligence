import numpy as np
import pandas as pd
import pytest

from network_intelligence import critical_path, pert


def test_the_textbook_formula():
    assert pert.expected([[2.0, 4.0, 12.0]])[0] == pytest.approx(5.0)
    assert pert.spread([[2.0, 4.0, 12.0]])[0] == pytest.approx(10 / 3.3)


def test_times_add_up_along_a_trip_and_so_do_squared_spreads():
    points = np.array([[10.0, 20.0, 40.0], [5.0, 10.0, 30.0], [1.0, 2.0, 3.0]])
    trips = pert.path(points, ["x", "x", "y"])
    assert trips.loc["x", "mean"] == pytest.approx(pert.expected(points[:2]).sum())
    assert trips.loc["x", "spread"] == pytest.approx(np.sqrt((pert.spread(points[:2]) ** 2).sum()))


def test_the_cushion_keeps_the_wanted_share_of_promises():
    random = np.random.default_rng(1)
    past, future = random.gamma(2, 1, 20_000), random.gamma(2, 1, 20_000)  # skewed on purpose: not a bell curve
    for share in (0.5, 0.8, 0.95):
        assert np.mean(future <= pert.cushion(past, share)) == pytest.approx(share, abs=0.01)


def test_a_later_deadline_never_has_a_smaller_chance():
    past = np.random.default_rng(2).normal(size=500)
    chances = pert.chance(np.arange(50, 200, 10), 100, 20, past)
    assert (np.diff(chances) >= 0).all() and chances.min() >= 0 and chances.max() <= 1


def test_float_swallows_a_delay_until_it_is_used_up():
    assert critical_path.passed_on([30, 90, 90], [60, 60, 120], need=60).tolist() == [30, 90, 30]


def test_the_turnaround_is_found_again():
    random = np.random.default_rng(3)
    stop, late = random.uniform(0, 240, 3000), random.uniform(20, 300, 3000)
    after = critical_path.passed_on(late, stop, need=70) + random.normal(0, 5, 3000)
    d = pd.DataFrame({"leg_no": 2, "late_started": late, "late_departed": after, "usual_stop": stop})
    assert critical_path.turnaround(d).idxmin() == 70


def test_lateness_is_measured_across_midnight():
    days = pd.date_range("2018-09-12", periods=6)
    start = days + pd.to_timedelta([1430, 1435, 1430, 1435, 1430, 1430 + 60], unit="min")  # one of them past midnight
    legs = pd.DataFrame({
        "route_id": "r", "origin": "a", "destination": "b", "leg_no": 1, "wait_min": 10.0,
        "started_at": start, "departed_at": start + pd.Timedelta("10min"), "ended_at": start + pd.Timedelta("3h"),
    })  # fmt: skip
    late = critical_path.lateness(legs, critical_path.usual_clock(legs))
    assert late.late_started.iloc[-1] == pytest.approx(60, abs=6)
    assert late.late_started.iloc[:-1].abs().max() <= 6
