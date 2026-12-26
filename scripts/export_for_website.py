"""Write the model's answers into one small file, so that a web page can show them without a server.

    python scripts/export_for_website.py delivery-data.js [answers.json]

Only predictions, medians, counts and hub positions go in. No row of the original data does. The second file is for
the website's own test: cascades worked out in C++, which the page has to reproduce to the minute.
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.manifold import TSNE

from network_intelligence import cascade, decide, network, pipeline, plots, settings, spatial, trips, warehouse
from network_intelligence import week as weeks
from network_intelligence.eta import Eta
from network_intelligence.explain import Explainer
from network_intelligence.kriging import Smooth, company_distance, road_distance
from network_intelligence.place import Place
from network_intelligence.spatial import Echo, Fit

DAY = pd.Timestamp("2018-09-27")  # the first day of the unseen week: only the training days are known
STARTS = 20  # hubs from which a visitor can send a truck
SURE = np.arange(5, 100, 5) / 100
REGIONS = (  # only for the colours of the picture. Node2Vec is never told
    ("Haryana", "Punjab", "Delhi", "Chandigarh", "Himachal Pradesh", "Uttarakhand", "Uttar Pradesh", "Rajasthan", "Jammu & Kashmir"),
    ("Karnataka", "Tamil Nadu", "Kerala", "Andhra Pradesh", "Telangana", "Pondicherry", "Goa"),
    ("West Bengal", "Bihar", "Jharkhand", "Orissa", "Assam", "Meghalaya", "Arunachal Pradesh", "Nagaland", "Tripura", "Mizoram", "Chhattisgarh"),
    ("Maharashtra", "Gujarat", "Madhya Pradesh", "Dadra and Nagar Haveli", "Daman & Diu"),
)  # fmt: skip


def own_names(labels: pd.Series, size: pd.Series) -> list[str]:
    """Short names that can be read, each only once. Of two hubs with one name, the smaller gets a number."""
    names = labels.map(lambda label: re.sub(r"(?<=[a-z])(?=[A-Z])", " ", plots.hub_name(label)))
    rank = size.reindex(names.index).fillna(0).groupby(names).rank(method="first", ascending=False).astype(int)
    return [n if k == 1 else f"{n} {k}" for n, k in zip(names, rank, strict=True)]


def learnt_places(drawn: pd.DataFrame, a: np.ndarray, b: np.ndarray, alike: int = 6) -> dict:
    """What Node2Vec learnt, ready to be drawn: a flat picture of its space, and the hubs closest to each hub.

    The picture has no north of its own, so it is turned (never stretched) until it lies as closely as possible over
    the map. Hubs outside the connected network keep [-1, -1]: a walk from the big hubs can't reach them.
    """
    n = len(drawn)
    z = pd.read_parquet(settings.ARTIFACTS / "node2vec.parquet").reindex(drawn.index).fillna(0.0).to_numpy()
    far = company_distance(z)
    np.fill_diagonal(far, np.inf)
    near = np.argsort(far, axis=1, kind="stable")[:, :alike]

    group = connected_components(csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]
    main_part = np.flatnonzero(group == np.bincount(group).argmax())
    far = far[np.ix_(main_part, main_part)]
    np.fill_diagonal(far, 0.0)
    flat = TSNE(2, metric="precomputed", init="random", perplexity=35, random_state=settings.SEED).fit_transform(far)
    flat -= flat.mean(axis=0)
    where = drawn[["lon", "lat"]].to_numpy(float)[main_part]
    known = where[:, 1] > 0
    where = (where - where[known].mean(axis=0)) * [np.cos(np.radians(22)), 1]
    flat = flat @ orthogonal_procrustes(flat[known], where[known])[0]
    flat = 1000 * (flat - flat.min(axis=0)) / np.ptp(flat, axis=0).max()
    picture = np.full((n, 2), -1)
    picture[main_part] = flat.round()
    region = drawn.state.map({state: k for k, states in enumerate(REGIONS) for state in states}).fillna(4).astype(int)
    same = (drawn.state.to_numpy()[near] == drawn.state.to_numpy()[:, None])[main_part].mean()
    print(
        f"{len(main_part)} hubs in the connected network; {100 * same:.0f}% of their closest look-alikes lie in the same state"
    )
    return {"flat": picture.ravel().tolist(), "alike": near.ravel().tolist(), "region": "".join(map(str, region))}


def main(out: str, answers: str | None = None) -> None:
    db = warehouse.connect()
    model, place = Eta.load(pipeline.MODEL), Place.load(pipeline.PLACE / f"{pipeline.CUTS[-1].date()}.npz")
    legs = warehouse.legs(db)
    training = legs[legs.split == "train"].reset_index(drop=True)
    hubs = db.execute("select * from hubs").df().set_index("hub")
    judged = pd.read_parquet(settings.ARTIFACTS / "hubs.parquet")

    # the typical week, in whole minutes
    route, stops = weeks.routes(legs)
    route["start"] = route.start.round().astype(int)
    for c in ("leave", "arrive", "total_min"):
        stops[c] = stops[c].round().astype(int)
    stops = stops[stops.route_id.isin(route.index) & (stops.origin != stops.destination)]
    timetable = cascade.Timetable(weeks.write_out(route, stops))

    flows = network.corridors(training)
    used = set(flows.origin) | set(flows.destination) | set(timetable.hubs)
    drawn = hubs.loc[sorted(h for h in used if h in hubs.index)].copy()
    drawn[["lat", "lon"]] = drawn[["lat", "lon"]].fillna(-1)  # a few hubs can't be placed, and are never drawn
    at = pd.Series(range(len(drawn)), drawn.index)
    sent = training.origin.value_counts()

    # 1. what if a hub is late?
    d = stops.sort_values(["route_id", "leg_no", "leave"])
    lines = []
    for r, g in d.groupby("route_id", sort=True):
        days = int(route.days[r][::-1], 2)  # Monday is the lowest bit
        lines.append([int(route.start[r]), days, *np.column_stack([
            at[g.origin], at[g.destination], g.leave, g.arrive - g.leave, g.total_min]).ravel().tolist()])  # fmt: skip
    late = [h for h in judged.index if h in timetable.index.index]

    saved = np.load(settings.ARTIFACTS / "echo.npz")
    names, w, n = list(saved["hubs"]), saved["w"], saved["trucks"]
    rho = float(saved["rho"])
    echo = Echo(Fit(rho, 0, np.array([saved["phi"], saved["eta"]]), np.zeros(2), 0, 0, 0, w), names)
    nights = np.einsum("i,hik->hk", n, echo.response(1)) / n
    parts, power = [], np.eye(len(n))
    for _ in range(3):
        parts.append(n @ power / n)
        power = rho * w @ power
    whole = echo.multiplier(n)
    parts = np.column_stack([*parts, nights[0] - sum(parts), nights[1], whole - nights[0] - nights[1]])
    echoes = {int(at[h]): (100 * parts[names.index(h)]).round().astype(int).tolist() for h in late if h in names}

    # 2. what to promise, and why
    starts = sent.index[:STARTS]
    runs = training[training.origin.isin(starts) & training.destination.isin(at.index)]
    runs = runs[runs.origin != runs.destination].groupby(["origin", "destination"]).agg(
        n=("leg_id", "size"), map_min=("map_min", "median"), map_km=("map_km", "median"), straight_km=("straight_km", "median"),
        truck_type=("truck_type", lambda t: t.mode()[0]), hour=("started_at", lambda t: int(t.dt.hour.mode()[0])),
    ).reset_index()  # fmt: skip
    runs = runs[runs.n >= 6].reset_index(drop=True)
    wide = runs.loc[runs.index.repeat(24)].reset_index(drop=True)
    wide = wide.assign(leg_no=1, legs_in_trip=1, route_id=None, trip_id=np.arange(len(wide)).astype(str), leg_id=np.arange(len(wide)),
                       started_at=DAY + pd.to_timedelta(np.tile(np.arange(24) * 60 + 30, len(runs)), unit="min"))  # fmt: skip
    points = model.points(trips.facts(db, place, wide, DAY)) * np.exp(model.card["shift"])
    points = points.round().astype(int).reshape(len(runs), 24, 3)
    z = np.quantile(model.card["past_z"], SURE)

    typical = trips.facts(db, place, training.sample(1500, random_state=settings.SEED))
    why = Explainer(db, model, place, training, hubs.reset_index(), typical)
    traits = list(network.TRAITS)
    reasons = []
    for k, r in runs.iterrows():
        told = why.hub(wide.iloc[[24 * k + r.hour]], DAY)
        near = [int(at[h]) for h in told.near.index if h in at.index][:6]
        adds = told.adds[told.adds.abs() >= 0.5].head(4)
        reasons.append([round(told.says), round(told.usual), round(100 * told.fidelity), near,
                        [v for t, m in adds.items() for v in (traits.index(t), round(m))]])  # fmt: skip

    # 3. which hubs to repair: the late trips of the unseen week
    whole_trips = pd.read_parquet(settings.ARTIFACTS / "test_trips.parquet")
    past = whole_trips.actual - (whole_trips["mean"] + model.card["z"]["0.80"] * whole_trips.spread)
    gap = judged[["wait_min", "unload_min"]]
    game = decide.Repairs.of(legs, past, gap)
    pick = [h in at.index for h in game.hubs]
    rows = []  # in tenths of a minute: how late, then hub and minutes saved, again and again
    for t in range(len(game.trips)):
        row = game.gain[t]
        pairs = [(int(at[game.hubs[h]]), round(10 * g)) for h, g in zip(row.indices, row.data, strict=True) if pick[h]]
        rows.append([max(1, int(np.ceil(10 * game.late[t]))), *[v for pair in pairs if pair[1] for v in pair]])
    minutes = decide.saved(legs[legs.split == "test"], gap)
    week = legs[legs.split == "test"]
    hours = (
        minutes.wait_min.groupby(week.origin)
        .sum()
        .add(minutes.unload_min.groupby(week.destination).sum(), fill_value=0)
        / 60
    )
    plans = json.loads((settings.ARTIFACTS / "plans.json").read_text(encoding="utf-8"))
    quiet = pipeline.spillover(judged, {h: [h] for h in judged.index if h in names and h in at.index})
    together = pipeline.spillover(judged, plans)
    together = {k: [round(float(together.loc[k, together.columns.isin(p)].sum()), 1),
                    round(float(together.loc[k, ~together.columns.isin(p)].sum()), 1)] for k, p in plans.items()}  # fmt: skip
    quiet = quiet.loc[:, quiet.columns.isin(at.index)]
    rest = quiet.drop(columns=[h for h in quiet.columns if h in judged.index]).sum(axis=1)

    # 4. where roads are slow: how much slower than their hour, their truck and their length explain
    often = sorted(sent[sent >= 5].index.intersection(drawn.index[drawn.lat > 0]))
    y = np.log(training.drive_min / training.map_min).to_numpy()
    slow = pd.Series(y - Smooth().fit(training, y).predict(training)).groupby(training.origin).mean()[often]
    around = (
        spatial.by_nearness(road_distance(*(hubs.loc[often, c].to_numpy(float) for c in ("lat", "lon"))), 8)
        @ slow.to_numpy()
    )

    audited = pd.read_parquet(settings.ARTIFACTS / "audit.parquet")[["centrality", "flow_importance", "breach_share"]]
    ranks = audited.rank(ascending=False, method="first").astype(int)

    roads = flows[flows.origin.isin(at.index) & flows.destination.isin(at.index)]
    whole_trips["past"] = (whole_trips.actual - whole_trips["mean"] - model.card["z"]["0.80"] * whole_trips.spread) / 60
    data = {
        "hubs": np.column_stack([100 * drawn.lon, 100 * drawn.lat, sent.reindex(drawn.index).fillna(0)]).round().astype(int).ravel().tolist(),
        "names": own_names(drawn.label, sent),
        "roads": np.column_stack([at[roads.origin], at[roads.destination], roads.trucks]).astype(int).ravel().tolist(),
        "routes": lines, "late": [int(at[h]) for h in late], "echo": echoes,
        "runs": [[int(at[r.origin]), int(at[r.destination]), round(r.map_min), int(r.n), r.hour, p[:, 1].tolist(),
                  (p[:, 1] - p[:, 0]).tolist(), (p[:, 2] - p[:, 1]).tolist()] for r, p in zip(runs.itertuples(), points, strict=True)],
        "z": z.round(3).tolist(), "traits": list(network.TRAITS.values()), "why": reasons,
        "trips": rows, "allTrips": len(whole_trips), "hours": {int(at[h]): round(float(hours.get(h, 0)), 1) for h in judged.index if h in at.index},
        "quiet": {int(at[h]): [round(float(rest[h]), 2), *[v for k in quiet.columns if k in judged.index and abs(quiet.loc[h, k]) >= 0.02
                                                          for v in (int(at[k]), round(float(quiet.loc[h, k]), 2))]] for h in quiet.index},
        "together": together,
        "slow": [v for h, own, near in zip(often, slow, around, strict=True) for v in (int(at[h]), round(100 * own), round(100 * near))],
        # one trip in a hundred: how many hours after its promise it ended, in tenths
        "past": [int(np.ceil(v) if v > 0 else np.floor(v)) for v in 10 * np.quantile(whole_trips.past, (np.arange(100) + 0.5) / 100)],
        **learnt_places(drawn, at[roads.origin].to_numpy(), at[roads.destination].to_numpy()),
        # centrality, flow importance and breach share in hundredths of a percent, each followed by the hub's rank
        "audit": {int(at[h]): [v for c in ranks for v in (round(float(1e4 * audited.loc[h, c]), 1), int(ranks.loc[h, c]))]
                  for h in audited.index if h in at.index and (h in late or ranks.loc[h].min() <= 8)},
        "audited": len(audited),
        "plans": {k: [int(at[h]) for h in p] for k, p in plans.items()},
    }  # fmt: skip
    note = "/* Written by scripts/export_for_website.py. Predictions, medians and counts, no row of the original data. */\n"
    text = note + "window.PNP_DELIVERY=" + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(
        f"{out}: {len(text.encode()) / 1024:.0f} KB; {len(runs)} roads, {len(late)} hubs to hold, {len(lines)} routes, {len(rows)} late trips"
    )
    for k, v in data.items():
        print(f"  {k:10s} {len(json.dumps(v, separators=(',', ':'), ensure_ascii=False).encode()) / 1024:6.1f} KB")

    if answers:
        rng = np.random.default_rng(1)
        made = []
        for _ in range(60):
            hub, start, held = (
                late[rng.integers(len(late))],
                1440 * int(rng.integers(7, 14)) + 60 * int(rng.integers(24)),
                int(rng.choice([15, 30, 60, 120, 240, 360])),
            )
            e = timetable.hold(hub, float(start), held)
            made.append({"hub": int(at[hub]), "start": start, "held": held, "summary": e.summary,
                         "lost": {int(at[h]): round(v, 3) for h, v in zip(e.hubs.hub, e.hubs.lost, strict=True)}})  # fmt: skip
        with open(answers, "w", encoding="utf-8") as f:
            json.dump(made, f)


if __name__ == "__main__":
    main(*sys.argv[1:])
