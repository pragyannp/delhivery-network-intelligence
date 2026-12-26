from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from network_intelligence import decide


@pytest.fixture
def problem():
    r = np.random.default_rng(4)
    hubs = [f"h{i}" for i in range(9)]
    rows = []
    for trip in range(150):
        way = r.choice(hubs, 3, replace=False)
        for no in range(2):
            rows.append({"trip_id": f"t{trip}", "origin": way[no], "destination": way[no + 1],
                         "wait_min": r.gamma(2, 40), "unload_min": r.gamma(1, 20), "drive_min": r.gamma(3, 40)})  # fmt: skip
    legs = pd.DataFrame(rows)
    late = pd.Series(r.normal(0, 60, 150), [f"t{i}" for i in range(150)])
    gap = pd.DataFrame({"wait_min": r.uniform(0, 1.5, 9), "unload_min": r.uniform(0, 1, 9)}, hubs)
    return legs, late, gap


def test_the_plan_is_the_best_of_all_plans(problem):
    legs, late, gap = problem
    p = decide.Repairs.of(legs, late, gap)
    for k in (1, 2, 3):
        plan, slack = decide.choose(p, k)
        best = min(p.left(c).sum() for c in combinations(p.hubs, k))
        assert p.left(plan).sum() == pytest.approx(best, rel=1e-4)
        assert slack < 1e-3 and len(plan) <= k


def test_a_dear_repair_is_not_chosen(problem):
    legs, late, gap = problem
    p = decide.Repairs.of(legs, late, gap)
    assert decide.choose(p, 9, repair_cost=1e9)[0] == []
    assert len(decide.choose(p, 9, repair_cost=0.0)[0]) >= 8


def test_gains_are_the_minutes_saved_at_both_ends(problem):
    legs, late, gap = problem
    p = decide.Repairs.of(legs, late, gap, part=0.5)
    cut = 1 - np.exp(-0.5 * gap)
    trip, hub = p.trips[0], legs[legs.trip_id == p.trips[0]].origin.iloc[1]  # its middle hub: unloads and waits there
    d = legs[legs.trip_id == trip]
    by_hand = d.wait_min.iloc[1] * cut.wait_min[hub] + d.unload_min.iloc[0] * cut.unload_min[hub]
    assert p.gain[0, p.hubs.index(hub)] == pytest.approx(by_hand)


def test_every_late_minute_is_blamed_once(problem):
    legs, late, _ = problem
    late = late[late > 0]
    usual = pd.DataFrame({"wait_min": 0.0, "drive_min": 0.0, "unload_min": 0.0},
                         pd.MultiIndex.from_frame(legs[["origin", "destination"]].drop_duplicates()))  # fmt: skip
    assert decide.blame(legs, late, usual).late_min.sum() == pytest.approx(late.sum())


def test_a_hub_is_measured_against_its_look_alikes():
    """Six quick and six slow hubs of one kind, and six of another kind that are all slow: those are left alone."""
    r = np.random.default_rng(0)
    kinds = {f"a{i}": (0, 20 if i < 6 else 80) for i in range(12)} | {f"b{i}": (1, 80) for i in range(6)}
    z = pd.DataFrame({h: np.eye(2)[k] + r.normal(0, 0.01, 2) for h, (k, _) in kinds.items()}).T
    rows = [{"origin": h, "destination": "x", "wait_min": w * r.lognormal(0, 0.1), "unload_min": 5.0, "map_min": r.uniform(30, 300),
             "started_at": pd.Timestamp("2018-09-12 20:00") + pd.Timedelta(hours=int(r.integers(0, 24))),
             "truck_type": "FTL", "leg_no": 1, "legs_in_trip": 1}
            for h, (_, w) in kinds.items() for _ in range(40)]  # fmt: skip
    gap = decide.standard(pd.DataFrame(rows), z, alike=5).wait_min
    assert gap[[f"a{i}" for i in range(6, 12)]].min() > 1.0
    assert gap[[f"b{i}" for i in range(6)]].max() < 0.2
