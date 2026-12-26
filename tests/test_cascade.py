import numpy as np
import pandas as pd
import pytest

from network_intelligence.cascade import Timetable, by_hand


def leg(trip, no, origin, destination, leave, arrive):
    day = pd.Timestamp("2018-09-12")
    left, came = day + pd.Timedelta(minutes=leave), day + pd.Timedelta(minutes=arrive)
    return {"trip_id": trip, "leg_no": no, "origin": origin, "destination": destination, "started_at": left,
            "departed_at": left, "ended_at": came, "total_min": arrive - leave}  # fmt: skip


@pytest.fixture
def small():
    """a -> b, then parcels change to b -> c, which runs at 300 and again at 1500. One truck goes on from b to d."""
    rows = [leg("t1", 1, "a", "b", 100, 200), leg("t1", 2, "b", "d", 330, 400), leg("t2", 1, "b", "c", 300, 420),
            leg("t3", 1, "b", "c", 1500, 1620), leg("zero", 1, "x", "y", 0, 1)]  # fmt: skip
    return Timetable(pd.DataFrame(rows).assign(leg_id=range(len(rows))))


def lost(t, held):
    return t.hold("a", 0.0, held).hubs.set_index("hub").lost.round(6).to_dict()


def test_a_delay_within_the_float_is_swallowed(small):
    # ready at 260, the truck to c leaves at 300: 40 minutes of float. The truck itself stands 130, needs 60.
    assert lost(small, 40) == {"b": 40, "c": 0, "d": 0}


def test_one_minute_more_costs_a_day(small):
    assert lost(small, 41) == {"b": 41, "c": 1200, "d": 0}


def test_a_truck_hands_on_what_its_stop_cannot_swallow(small):
    assert lost(small, 100)["d"] == 30


def test_no_delay_loses_nothing(small):
    assert set(lost(small, 0).values()) == {0}


def random_timetable(seed):
    r = np.random.default_rng(seed)
    rows = []
    for trip in range(500):
        at, clock = r.integers(12), r.uniform(0, 9000)
        for no in range(1, r.integers(2, 5)):
            to = (at + r.integers(1, 12)) % 12
            arrive = clock + r.uniform(30, 400)
            rows.append(leg(f"t{trip}", no, f"h{at:02d}", f"h{to:02d}", clock, arrive))
            at, clock = to, arrive + r.exponential(60)
    return Timetable(pd.DataFrame(rows).assign(leg_id=range(len(rows))))


@pytest.mark.parametrize("seed", range(4))
def test_cpp_agrees_with_plain_python(seed):
    t, r = random_timetable(seed), np.random.default_rng(seed)
    for hub in r.choice(t.hubs, 5, replace=False):
        start, held = float(r.uniform(0, 7000)), float(r.choice([15, 60, 240, 900]))
        fast, slow = t.hold(hub, start, held).hubs.set_index("hub").lost, by_hand(t, hub, start, held)
        assert set(fast.index) == set(slow.index)
        assert np.allclose(fast.reindex(slow.index), slow)


def test_many_events_give_the_same_totals_as_one_by_one():
    t = random_timetable(9)
    hubs, start, held = t.hubs[:6], np.linspace(500, 6000, 6), np.full(6, 120.0)
    many = t.many(hubs, start, held)
    for k, hub in enumerate(hubs):
        one = t.hold(hub, float(start[k]), 120.0)
        assert many.hubs_reached[k] == len(one.hubs)
        assert many.hours_lost[k] == pytest.approx(one.hubs.lost.sum() / 60)
        assert many.missed[k] == one.hubs.missed.sum()


def test_a_longer_delay_is_never_cheaper():
    t = random_timetable(5)
    for hub in t.hubs[:6]:
        losses = [t.hold(hub, 2000.0, held).hubs.lost.sum() for held in (0, 30, 90, 200, 500)]
        assert (np.diff(losses) >= -1e-6).all()


def test_connections_agree_with_the_event_and_work_both_ways(small):
    first = small.legs[(small.legs.i == small.index["a"])]
    late, early = small.connections(first, 41.0), small.connections(first, -20.0)
    assert late[["float", "lost", "weight"]].to_numpy().tolist() == [[40, 1200, 1]]
    assert early.lost.tolist() == [0]


def test_coming_earlier_can_only_help():
    t = random_timetable(11)
    c = t.connections(t.legs.iloc[100:400], -500.0)
    assert (c.lost <= 0).all() and (c.lost < 0).any()
    assert c.groupby("arrival").weight.sum().max() <= 1 + 1e-9
