"""The model as a web service.   python -m network_intelligence serve   then open http://127.0.0.1:8000/docs

POST /promise   a truck and its stops        ->  a, m and b for every leg, and the arrival to promise
POST /cascade   a hub, an hour, a delay      ->  who is late because of it, and by how much
GET  /why       a hub                        ->  its look-alikes, and what makes the model expect a long stay
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NaiveDatetime

from . import __version__, cascade, network, pert, pipeline, settings, trips, warehouse, week
from .eta import Eta
from .explain import Explainer
from .place import Place

log = logging.getLogger("network_intelligence.api")
HubCode = Annotated[str, Field(pattern=r"^IND[0-9A-Z]{8,9}$", examples=["IND000000ACB"])]
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


class Ask(BaseModel):
    """A truck and its stops, in order. Two stops are one leg."""

    model_config = ConfigDict(extra="forbid")
    stops: Annotated[list[HubCode], Field(min_length=2, max_length=12)]
    starts_at: NaiveDatetime | AwareDatetime = Field(
        description="When the truck is scanned in at the first hub, in Indian time", examples=["2018-10-04T21:30:00"]
    )
    truck_type: Literal["FTL", "Carting"] = "FTL"
    sure: float = Field(
        settings.PROMISE, ge=0.05, le=0.99, description="The share of such promises that should be kept"
    )


class Leg(BaseModel):
    origin: str
    destination: str
    good_day_min: float
    usual_day_min: float
    bad_day_min: float
    past_runs: int


class Answer(BaseModel):
    promise: datetime = Field(description="The arrival to promise")
    expected_min: float
    spread_min: float
    map_min: float = Field(description="What the map says, driving only")
    legs: list[Leg]


class Delay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hub: HubCode
    day: Literal[DAYS] = "Thursday"
    hour: int = Field(20, ge=0, le=23)
    held_min: float = Field(
        120, ge=1, le=720, description="How long every truck is held that leaves in the next six hours"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = app.state
    s.model, s.place = Eta.load(pipeline.MODEL), Place.load(pipeline.PLACE / f"{pipeline.CUTS[-1].date()}.npz")
    s.db = warehouse.connect()
    legs, hubs = warehouse.legs(s.db), s.db.execute("select * from hubs").df()
    s.labels = hubs.set_index("hub").label
    s.week = cascade.Timetable(week.typical(legs))
    learnt = legs[legs.split == "train"]
    typical = trips.facts(s.db, s.place, learnt.sample(min(2000, len(learnt)), random_state=settings.SEED))
    s.why, s.learnt = Explainer(s.db, s.model, s.place, learnt, hubs, typical), learnt
    s.legs = len(legs)
    yield
    s.db.close()


app = FastAPI(
    title="Delhivery network intelligence",
    version=__version__,
    lifespan=lifespan,
    description="What time to promise, how far a delay travels, and why the model thinks so.",
)


@app.middleware("http")
async def write_down(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    took = 1000 * (time.perf_counter() - started)
    log.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code, took)
    return response


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "version": __version__, "legs_in_memory": request.app.state.legs}


@app.get("/hubs")
def hubs(request: Request, search: Annotated[str, Query(min_length=2, max_length=40)]) -> list[dict]:
    """Find a hub's code by its name."""
    find = "select hub, label from hubs where contains(lower(label), lower(?)) order by label limit 25"
    return [{"hub": h, "label": n} for h, n in request.app.state.db.cursor().execute(find, [search]).fetchall()]


@app.post("/promise")
def promise(ask: Ask, request: Request) -> Answer:
    """When will it arrive, and what should we promise?"""
    s = request.app.state
    start = pd.Timestamp(ask.starts_at.replace(tzinfo=None))
    legs = _legs(s.db, ask, start)
    points = trips.plan(s.db, s.model, s.place, legs, s.model.card["shift"])
    runs = trips.facts(s.db, s.place, legs, start.normalize()).corridor_runs
    whole = pert.path(points.to_numpy(), ["trip"] * len(legs)).iloc[0]
    levels = np.linspace(0.005, 0.995, len(s.model.card["past_z"]))
    z = float(np.interp(ask.sure, levels, s.model.card["past_z"]))
    return Answer(
        promise=start + timedelta(minutes=round(whole["mean"] + z * whole.spread)),
        expected_min=round(whole["mean"], 1),
        spread_min=round(whole.spread, 1),
        map_min=float(legs.map_min.sum()),
        legs=[
            Leg(origin=x.origin, destination=x.destination, good_day_min=round(a, 1), usual_day_min=round(m, 1),
                bad_day_min=round(b, 1), past_runs=int(n))
            for x, (a, m, b), n in zip(legs.itertuples(), points.to_numpy(), runs, strict=True)
        ],
    )  # fmt: skip


@app.post("/cascade")
def delay(ask: Delay, request: Request) -> dict:
    """How far does this delay travel? On the typical week, following the parcels that wait at the hub."""
    s = request.app.state
    if ask.hub not in s.week.index.index:
        raise HTTPException(404, f"No regular truck route touches {ask.hub}.")
    start = (7 + DAYS.index(ask.day)) * 1440.0 + ask.hour * 60  # the second week, so that trucks are already under way
    event = s.week.hold(ask.hub, start, ask.held_min)
    worst = event.hubs[event.hubs.lost >= 1].sort_values("lost", ascending=False).head(20)
    return event.summary | {
        "worst": [
            {"hub": h, "label": s.labels.get(h), "hours_lost": round(x / 60, 1)}
            for h, x in zip(worst.hub, worst.lost, strict=True)
        ]
    }


@app.get("/why")
def why(request: Request, hub: HubCode) -> dict:
    """Why does the model expect a truck to stand long, or not so long, at this hub?"""
    s = request.app.state
    own = s.learnt[s.learnt.origin == hub]
    if len(own) < 5:
        raise HTTPException(404, f"Too few trucks left {hub} to explain anything.")
    road = own.destination.value_counts().index[0]
    told = s.why.hub(own[own.destination == road].tail(1), pipeline.CUTS[-1])
    return {
        "hub": hub, "label": s.labels.get(hub), "towards": s.labels.get(road),
        "model_says_min": round(told.says), "at_similar_hubs_min": round(told.usual), "fidelity": round(told.fidelity, 2),
        "because": {network.TRAITS[t]: round(v, 1) for t, v in told.adds.items()},
        "look_alikes": [{"hub": h, "label": s.labels.get(h), "similarity": round(v, 2)} for h, v in told.near.head(6).items()],
    }  # fmt: skip


def _legs(db, ask: Ask, start: pd.Timestamp) -> pd.DataFrame:
    """The legs of the question, with the map's time for each. The map isn't asked again: past trips know its answer."""
    find = "select median(map_min), median(map_km) from legs where origin = ? and destination = ?"
    rows = []
    for i, (a, b) in enumerate(zip(ask.stops, ask.stops[1:], strict=False)):
        minutes, km = db.cursor().execute(find, [a, b]).fetchone()
        if minutes is None:
            raise HTTPException(404, f"No truck in the data ever drove from {a} to {b}, so there is no map time.")
        rows.append((i, "asked", None, a, b, ask.truck_type, minutes, km, i + 1, len(ask.stops) - 1, start))
    columns = ["leg_id", "trip_id", "route_id", "origin", "destination", "truck_type", "map_min", "map_km", "leg_no"]
    return pd.DataFrame(rows, columns=[*columns, "legs_in_trip", "started_at"])
