import numpy as np
import pandas as pd
import pytest

from network_intelligence import lime


@pytest.fixture
def space():
    r = np.random.default_rng(0)
    traits = pd.DataFrame(r.normal(size=(400, 6)), [f"h{i}" for i in range(400)], list("abcdef"))
    distance = np.sqrt(((traits - traits.iloc[0]) ** 2).sum(axis=1)) / 5
    return traits, distance


def test_a_straight_line_is_explained_completely(space):
    traits, distance = space
    answer = lambda hubs: 30 + traits.loc[hubs, "a"].to_numpy() * 12 - traits.loc[hubs, "d"].to_numpy() * 7  # noqa: E731
    why = lime.place(answer, "h0", distance, traits, keep=2)
    assert set(why.adds.index) == {"a", "d"}
    assert why.fidelity > 0.99
    assert why.usual + why.adds.sum() == pytest.approx(why.says, abs=0.7)


def test_the_slope_is_the_local_one(space):
    """f bends: it falls in a where a is low and rises where a is high. LIME has to see the slope around the hub."""
    traits, _ = space
    answer = lambda hubs: traits.loc[hubs, "a"].to_numpy() ** 2  # noqa: E731
    for hub, sign in ((traits.a.idxmax(), 1), (traits.a.idxmin(), 1)):  # far out on either side: more than nearby hubs
        distance = (traits.a - traits.a[hub]).abs()
        assert np.sign(lime.place(answer, hub, distance, traits, near=60, keep=1).adds.iloc[0]) == sign


def test_only_near_hubs_are_asked(space):
    traits, distance = space
    asked = []
    lime.place(lambda hubs: asked.extend(hubs) or np.arange(len(hubs), dtype=float), "h0", distance, traits, near=30)
    assert asked[0] == "h0" and len(asked) == 31
    assert distance[asked[1:]].max() <= distance.drop("h0").nsmallest(30).max()


def test_a_leg_is_split_into_its_groups():
    r = np.random.default_rng(1)
    typical = pd.DataFrame(r.normal(size=(300, 4)), columns=list("abcd"))
    facts = pd.DataFrame([[2.0, -1.0, 3.0, 0.0]], columns=list("abcd"))
    answer = lambda t: (5 + 4 * t.a + 2 * t.b - t.c).to_numpy()  # noqa: E731
    why = lime.leg(answer, facts, typical, {"first": ["a", "b"], "second": ["c"], "third": ["d"]}, borrowed=300)
    assert why.says == pytest.approx(5 + 8 - 2 - 3)
    assert why.fidelity > 0.999
    assert why.adds["first"] == pytest.approx(6 - (4 * typical.a + 2 * typical.b).mean(), abs=0.4)
    assert abs(why.adds["third"]) < 0.05


def test_a_road_without_a_record_can_be_explained_too():
    r = np.random.default_rng(5)
    typical = pd.DataFrame({"record": pd.array([1, 2, None, 4] * 25, dtype="Int64"), "hour": r.uniform(0, 24, 100)})
    new_road = pd.DataFrame({"record": pd.array([None], dtype="Int64"), "hour": [20.0]})
    answer = lambda t: np.where(np.isnan(t.record), 10.0, 3.0) + 0.1 * t.hour  # noqa: E731
    told = lime.leg(answer, new_road, typical, {"record": ["record"], "hour": ["hour"]})
    assert told.adds["record"] == pytest.approx(7.0 * 0.75, abs=0.6)  # three typical roads in four have a record
    assert told.says == pytest.approx(12.0)
