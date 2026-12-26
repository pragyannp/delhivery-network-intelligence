"""The web service, asked the way another program would ask it."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(found):
    from network_intelligence.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def ask(legs):
    some = legs.trip_id[legs.legs_in_trip == 3].iloc[0]
    trip = legs[legs.trip_id == some].sort_values("leg_no")
    return {"stops": [*trip.origin, trip.destination.iloc[-1]], "starts_at": "2018-10-05T21:30:00", "truck_type": "FTL"}


def test_health(client, legs):
    assert client.get("/health").json()["legs_in_memory"] == len(legs)


def test_a_surer_promise_is_a_later_one(client, ask):
    calm, strict = (client.post("/promise", json={**ask, "sure": s}).json() for s in (0.5, 0.95))
    assert ask["starts_at"] < calm["promise"] < strict["promise"]
    assert len(calm["legs"]) == 3
    assert all(leg["good_day_min"] <= leg["usual_day_min"] <= leg["bad_day_min"] for leg in calm["legs"])


def test_a_longer_delay_reaches_at_least_as_many_hubs(client, ask):
    asked = {"hub": ask["stops"][0], "day": "Tuesday", "hour": 12}
    short, long = (client.post("/cascade", json={**asked, "held_min": m}).json() for m in (30, 600))
    assert short["hubs reached"] == long["hubs reached"] and short["hubs late"] <= long["hubs late"]


def test_the_reasons_come_with_their_fidelity(client, ask):
    told = client.get("/why", params={"hub": ask["stops"][0]}).json()
    assert 0 <= told["fidelity"] <= 1 and told["because"] and told["look_alikes"]


def test_unknown_roads_and_bad_questions(client, ask):
    assert client.post("/promise", json={**ask, "stops": ["IND999999AAA", ask["stops"][0]]}).status_code == 404
    assert client.post("/cascade", json={"hub": "IND999999AAA"}).status_code == 404
    for wrong in (
        {"stops": ask["stops"][:1]},
        {"truck_type": "Bicycle"},
        {"sure": 1.0},
        {"starts_at": "soon"},
        {"extra": 1},
    ):
        assert client.post("/promise", json={**ask, **wrong}).status_code == 422, wrong


def test_hub_search(client):
    found = client.get("/hubs", params={"search": "city1"}).json()
    assert {h["label"].split("_")[0] for h in found} == {"City1", "City10", "City11"}
