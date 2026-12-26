"""From the raw file to a decision, one step at a time. Every step leaves its result in artifacts/.

build     the raw file becomes a warehouse, and nine checks are run on it
place     at seven dates: Node2Vec, and the habits of hubs and roads known by then
train     the three models for a good, a usual and a bad day, and what they manage on days they have not seen
test      the last week, opened once
decide    the late minutes, the cascade, and the hubs worth repairing
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from . import audit, cascade, critical_path, evaluate, pert, settings, spatial, trips, warehouse
from . import node2vec as nv
from . import week as week_
from .decide import Repairs, blame, choose, saved, standard
from .eta import FEATURES, LEG, RECORDS, Eta, slowness
from .kriging import Smooth, company_distance
from .network import road_distance
from .place import VIEWS, Place

log = logging.getLogger(__name__)
PLACE = settings.ARTIFACTS / "place"
MODEL = settings.ARTIFACTS / "model"
CUTS = [pd.Timestamp(d) for d in settings.CUTS]


def winner() -> nv.Settings:
    """The Node2Vec settings that won the exam (python -m network_intelligence.training)."""
    found = json.loads((settings.REPORTS / "node2vec_training.json").read_text(encoding="utf-8"))["winner"]
    return nv.Settings(**found)


def embed(legs: pd.DataFrame, starts: int = 4) -> pd.DataFrame:
    """Several trainings from different starts, side by side: the luck of one start averages out."""
    how = replace(winner(), epochs=4)
    runs = [nv.train(legs, replace(how, seed=how.seed + s))[0].add_prefix(f"s{s}_") for s in range(starts)]
    return pd.concat(runs, axis=1) / np.sqrt(starts)


def one_start(seed: int) -> pd.DataFrame:
    """Node2Vec on all the training days, from one start."""
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
    return nv.train(legs[legs.split == "train"], replace(winner(), epochs=4, seed=seed))[0]


def place_at(cut: pd.Timestamp, views: tuple[str, ...] = tuple(VIEWS)) -> str:
    """What was known at `cut`, applied to the legs from then until the next cut."""
    with warehouse.connect() as db:
        legs, hubs = warehouse.legs(db), db.execute("select * from hubs order by hub").df()
    known = legs[legs.ended_at < cut]
    until = next((c for c in CUTS if c > cut), legs.started_at.max() + pd.Timedelta(days=1))
    asked = legs[(legs.started_at >= cut) & (legs.started_at < until)]
    z = embed(known)
    PLACE.mkdir(parents=True, exist_ok=True)
    for view in views:
        model = Place.learn(known, hubs, z, view)
        table = model.features(asked).assign(leg_id=asked.leg_id)
        table.to_parquet(PLACE / f"{cut.date()} {view}.parquet")
        if view == "map and network":
            model.save(PLACE / f"{cut.date()}.npz")
    return str(cut.date())


def place(workers: int = 4) -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # set before the workers start: one thread each
    with ProcessPoolExecutor(workers) as pool:
        for done in pool.map(place_at, reversed(CUTS)):
            log.info("place at %s", done)
        starts = [z.add_prefix(f"s{s}_") for s, z in enumerate(pool.map(one_start, range(1, 11)))]
    # who resembles whom, over all training days: for the decision and the explanations
    (pd.concat(starts, axis=1) / np.sqrt(len(starts))).to_parquet(settings.ARTIFACTS / "node2vec.parquet")


def table(db, legs: pd.DataFrame, view: str = "map and network") -> pd.DataFrame:
    """Everything the model is told about every leg, in the order of `legs`."""
    records = warehouse.make_features(db, warehouse.leg_requests(legs)).set_index("request_id")
    where = pd.concat([pd.read_parquet(PLACE / f"{c.date()} {view}.parquet") for c in CUTS]).set_index("leg_id")
    return records.join(where).reindex(legs.leg_id).reset_index(drop=True)


def shift(y: np.ndarray, points: np.ndarray, map_min: np.ndarray) -> list[float]:
    """How far a, m and b have to move (in logs) to be passed by exactly 5%, 50% and 95% of unseen trucks."""
    logs = np.log(points / map_min[:, None])
    return [float(np.quantile(y - logs[:, j], q)) for j, q in enumerate(pert.LEVELS)]


def rolling(legs: pd.DataFrame, x: pd.DataFrame, features: list[str] | None = None, levels=pert.LEVELS) -> pd.DataFrame:
    """a, m and b for the validation days, each time from a model that knew only earlier days."""
    out = []
    y = slowness(legs)
    for n, (_, learn, ask) in enumerate(evaluate.folds(legs)):
        model = Eta(levels=levels, **({"features": features} if features else {})).fit(x[learn], y[learn])
        points = model.points(x[ask])
        out.append(pd.DataFrame(points, columns=["a", "m", "b"][: len(levels)]).assign(row=np.flatnonzero(ask), fold=n))
    return pd.concat(out).set_index("row")


def train() -> dict:
    """Validation on four windows, then the final model. Returns what it managed on days it had not seen."""
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
        x = table(db, legs)
        y, size = slowness(legs), legs.map_min.to_numpy()
        seen = rolling(legs, x)
        by_leg = seen.set_axis(legs.leg_id.to_numpy()[seen.index], axis=0).rename_axis("leg_id")
        by_leg.to_parquet(settings.ARTIFACTS / "validation_legs.parquet")
        move = shift(y[seen.index], seen[["a", "m", "b"]].to_numpy(), size[seen.index])
        # whole trips on the same days, planned from their start
        whole = db.execute("select trip_id, is_complete from trips").df().set_index("trip_id").is_complete
        made = []
        for n, (start, learn, ask) in enumerate(evaluate.folds(legs)):
            model = Eta().fit(x[learn], y[learn])
            others = seen.fold != n
            rows = seen.index[others]
            fold_move = shift(y[rows], seen.loc[others, ["a", "m", "b"]].to_numpy(), size[rows])
            trip_starts = legs.groupby("trip_id").started_at.transform("min")
            of = legs[legs.trip_id.isin(legs.trip_id[ask]) & (trip_starts >= start)]
            points = trips.plan(db, model, Place.load(PLACE / f"{start.date()}.npz"), of, fold_move)
            made.append((of, points, n))
        t = pd.concat([trips.summed(of, p, whole).assign(fold=n) for of, p, n in made])
        t = t[~t.index.duplicated()]
        t["z"] = pert.score(t.actual, t["mean"], t.spread)
        t.to_parquet(settings.ARTIFACTS / "validation_trips.parquet")
        final = Eta().fit(x[evaluate.learnable(legs)], y[evaluate.learnable(legs)])
        final.card = {
            "shift": move,
            "z": {f"{s:.2f}": pert.cushion(t.z.to_numpy(), s) for s in settings.PROMISES},
            "past_z": np.quantile(t.z, np.linspace(0.005, 0.995, 199)).round(4).tolist(),
            "learnt_from": f"{int(evaluate.learnable(legs).sum()):,} legs, 15 to 26 September 2018",
        }
        final.save(MODEL)
    return {"shift": move, "z": final.card["z"], "trips": len(t)}


def promises(t: pd.DataFrame, before: pd.DataFrame, legs: pd.DataFrame, x: pd.DataFrame, z80: float) -> pd.DataFrame:
    """What an 80% promise costs under three rules. The simple rules get their best multiplier from `before`."""
    learn = legs[legs.ended_at < pd.Timestamp(settings.VALIDATION_STARTS[0])]
    simple = pd.DataFrame({
        "trip_id": legs.trip_id, "the map": legs.map_min, "what the route usually takes": evaluate.own_record(learn, legs, x)
    }).groupby("trip_id").sum()  # fmt: skip
    promised = {}
    for rule in simple:
        ratio = (before.actual / simple[rule].reindex(before.index)).quantile(settings.PROMISE)
        promised[f"{rule}, times a constant"] = simple[rule].reindex(t.index) * ratio
    promised["PERT on the model's three points"] = t["mean"] + z80 * t.spread
    rows = {}
    for rule, promise in promised.items():
        late = (t.actual - promise).clip(lower=0)
        early = (promise - t.actual).clip(lower=0)
        rows[rule] = {
            "kept (%)": 100 * (late == 0).mean(), "promised (h)": promise.mean() / 60, "late minutes per trip": late.mean(),
            "cost (min)": (settings.LATE_COST * late + early).mean(),
        }  # fmt: skip
    return pd.DataFrame(rows).T


def test() -> dict:
    """The last week, for the rules and models that were settled before it was opened."""
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
        x = table(db, legs)
        y, learn = slowness(legs), evaluate.learnable(legs)
        week = (legs.split == "test").to_numpy()
        train, asked, facts = legs[learn], legs[week], x[week]
        model, place = Eta.load(MODEL), Place.load(PLACE / f"{CUTS[-1].date()}.npz")
        points = model.points(facts) * np.exp(model.card["shift"])
        plain = Eta(features=RECORDS, levels=(0.5,)).fit(x[learn], y[learn]).points(facts)[:, 0]
        says = {
            "the map": asked.map_min.to_numpy(),
            "the map times a constant": evaluate.map_rule(train, asked),
            "what the route usually takes": evaluate.own_record(train, asked, facts),
            "habits of similar roads (kriging)": np.exp(facts.place_total.to_numpy()) * asked.map_min.to_numpy(),
            "boosted trees without the network": plain,
            "boosted trees with the network": points[:, 1],
        }
        actual, new = asked.total_min.to_numpy(), (facts.corridor_runs == 0).to_numpy()
        ladder = pd.DataFrame({k: evaluate.errors(actual, v) | {"on new roads (min)": np.abs(v - actual)[new].mean()}
                               for k, v in says.items()}).T  # fmt: skip
        ours, trip = says["boosted trees with the network"], asked.trip_id.to_numpy()
        better = {k: evaluate.difference(actual, ours, v, trip) for k, v in says.items() if v is not ours}
        better["without the network, new roads"] = evaluate.difference(actual[new], ours[new], plain[new], trip[new])
        pd.DataFrame(points, asked.leg_id, ["a", "m", "b"]).to_parquet(settings.ARTIFACTS / "test_legs.parquet")

        whole = db.execute("select trip_id, is_complete from trips").df().set_index("trip_id").is_complete
        t = trips.summed(asked, trips.plan(db, model, place, asked, model.card["shift"]), whole)
        t.to_parquet(settings.ARTIFACTS / "test_trips.parquet")
        kept = {
            s: float((t.actual <= t["mean"] + model.card["z"][f"{s:.2f}"] * t.spread).mean()) for s in settings.PROMISES
        }
        before = pd.read_parquet(settings.ARTIFACTS / "validation_trips.parquet")
        worth = promises(t, before, legs, x, model.card["z"]["0.80"])
    ladder.to_csv(settings.REPORTS / "ladder_test.csv")
    return {
        "legs": len(asked), "new roads": int(new.sum()), "ladder": ladder.round(3).to_dict("index"), "better by (min)": better,
        "between a and b (%)": float(100 * ((actual > points[:, 0]) & (actual <= points[:, 2])).mean()),
        "trips": len(t), "kept": kept, "trip errors": evaluate.errors(t.actual, t["mean"]), "promises": worth.round(2).to_dict("index"),
    }  # fmt: skip


def ladder(view: str | None, name: str = "") -> pd.DataFrame:
    """One rung of the validation ladder: the boosted trees with one view of the network, or with none."""
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
        x = table(db, legs, view or "hubs only")
    rows = rolling(legs, x, FEATURES if view else RECORDS, levels=(0.5,))
    actual, guess = legs.total_min.to_numpy()[rows.index], rows.a.to_numpy()
    new = (x.corridor_runs == 0).to_numpy()[rows.index]
    out = evaluate.errors(actual, guess) | {"on new roads (min)": float(np.abs(guess - actual)[new].mean())}
    return pd.DataFrame([out], [name or view or "no network"])


def advantage() -> dict:
    """What Node2Vec gives to gradient boosting: the same trees, told more and more about the two hubs of a leg.

    Everything about a hub comes from the days before the legs that are asked for. The first window is the test week,
    the other two are earlier days, to see whether the gain is a matter of chance.
    """
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
        x = table(db, legs)
        label = db.execute("select hub, label from hubs").df().set_index("hub").label
    y, actual, learn = slowness(legs), legs.total_min.to_numpy(), evaluate.learnable(legs)
    ends = [*CUTS[1:], legs.started_at.max() + pd.Timedelta(days=1)]
    out: dict = {"windows": {}}
    for cut, until in list(zip(CUTS, ends, strict=True))[:-4:-1]:
        old = Place.load(PLACE / f"{cut.date()}.npz")
        z = pd.DataFrame(old.z, old.hubs)
        z = z[(z != 0).any(axis=1)]
        known = learn & (legs.ended_at < cut).to_numpy()
        hubs = audit.hubs(legs[(legs.ended_at < cut).to_numpy()])
        full = audit.attach(audit.attach(x, legs, hubs), legs, audit.embedding(z))
        graph = [f"{side}_{c}" for side in audit.SIDES for c in audit.COLUMNS]
        walks = [c for c in full.columns if "_n2v_" in c]
        told = {
            "trip data only": LEG, "+ Node2Vec": LEG + walks, "+ centrality, flow importance, breach": LEG + walks + graph,
            "+ records of the roads": FEATURES,
        }  # fmt: skip
        asked = (
            legs.split == "test" if cut == CUTS[-1] else (legs.started_at >= cut) & (legs.started_at < until)
        ).to_numpy()
        trip, first, rows = legs.trip_id.to_numpy()[asked], None, {}
        for name, columns in told.items():
            says = Eta(features=columns, levels=(0.5,)).fit(full[known], y[known]).points(full[asked])[:, 0]
            first = says if first is None else first
            rows[name] = evaluate.errors(actual[asked], says) | {
                "better by (min)": evaluate.difference(actual[asked], says, first, trip)
            }
        out["windows"][str(cut.date())] = {"legs": int(asked.sum()), "models": rows}
        if cut == CUTS[-1]:
            hubs.to_parquet(settings.ARTIFACTS / "audit.parquet")
            for c in ("centrality", "flow_importance", "breach_share"):
                out[c] = {label[h]: round(float(v), 4) for h, v in hubs[c].nlargest(8).items()}
            out["breach share of the top five (%)"] = float(100 * hubs.breach_share.nlargest(5).sum())
            out["hubs"] = len(hubs)
    return out


def decide() -> dict:
    """Which hubs to repair. Chosen on validation days (19 to 26 September), judged on the test week after them."""
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
        hubs = db.execute("select * from hubs").df().set_index("hub")
    learnt, week = legs[legs.split == "train"], legs[legs.split == "test"]
    model = Eta.load(MODEL)
    z80 = model.card["z"]["0.80"]
    seen, unseen = (pd.read_parquet(settings.ARTIFACTS / f"{n}_trips.parquet") for n in ("validation", "test"))
    late = {k: t.actual - (t["mean"] + z80 * t.spread) for k, t in (("seen", seen), ("unseen", unseen))}

    # what a late minute hands on: parcels that have to change trucks where the trip ends
    real = cascade.Timetable(legs)
    days = real.legs[real.legs.arrive.between(2 * 1440, 13 * 1440)]
    hour = real.connections(days, 60.0)
    each = (hour.weight * hour.lost).groupby(hour["at"]).sum(), hour.groupby("at").arrival.nunique()
    overall = average(hour.lost, hour.weight) / 60
    handed = ((each[0] / 60 + 200 * overall) / (each[1] + 200)).rename(index=dict(enumerate(real.hubs)))
    ends = legs.sort_values("leg_no").groupby("trip_id").destination.last()
    weight = 1 + ends.map(handed).fillna(0.0)

    z = pd.read_parquet(settings.ARTIFACTS / "node2vec.parquet")
    gap = standard(learnt, z)
    sides = {k: Repairs.of(legs, v, gap, weight=weight) for k, v in late.items()}
    stand = saved(learnt, gap)
    by_hub = (
        stand.wait_min.groupby(learnt.origin)
        .sum()
        .add(stand.unload_min.groupby(learnt.destination).sum(), fill_value=0)
    )
    busiest = list(gap.trucks.sort_values(ascending=False).index)
    plans, rows = {}, []
    for k in (1, 2, 3, 5, 8, 10, 15, 20):
        plans[k], slack = choose(sides["seen"], k)
        for name, chosen in (("best plan", plans[k]), ("busiest hubs", busiest[:k])):
            for when, side in sides.items():
                rows.append({"hubs": k, "rule": name, "days": when, "gap": slack} | side.result(chosen))
    table_ = pd.DataFrame(rows)
    table_.to_csv(settings.REPORTS / "repair_plans.csv", index=False)

    usual = learnt.groupby(["origin", "destination"])[["wait_min", "drive_min", "unload_min"]].median()
    where = blame(legs, late["unseen"].clip(lower=0)[lambda s: s > 0], usual)
    kinds = where.groupby("kind").late_min.sum()
    at_hubs = where[where.kind != "road"].groupby("where").late_min.sum().sort_values(ascending=False)

    # the cascade on a typical week: two hours at each big hub, at every second hour of every day
    timetable = cascade.Timetable(week_.typical(legs))
    big = [h for h in gap.index if h in timetable.index.index]
    events = [(h, 1440.0 * d + 60 * u) for h in big for d in range(7, 14) for u in range(0, 24, 2)]
    many = timetable.many([e[0] for e in events], np.array([e[1] for e in events]), np.full(len(events), 120.0))
    many = many[many.trucks_held > 0]
    danger = many.groupby("hub")[["hubs_reached", "hubs_late", "missed", "hours_lost"]].mean()

    five = plans[5]
    everything = gap.join(by_hub.rename("standing_saved_min")).join(danger).join(at_hubs.rename("late_min_test"))
    everything = everything.assign(label=hubs.label, city=hubs.city, chosen=everything.index.isin(five))
    everything.to_parquet(settings.ARTIFACTS / "hubs.parquet")
    (settings.ARTIFACTS / "plans.json").write_text(json.dumps(plans, indent=1), encoding="utf-8")

    minutes = saved(week, gap.loc[five])  # the test week with the five repaired
    truck_hours = week.total_min.sum() / 60
    at = real.legs.set_index("leg_id")
    earlier = pd.Series(minutes.sum(axis=1).to_numpy(), week.leg_id.to_numpy())
    earlier = earlier[(earlier > 0) & earlier.index.isin(at.index)]
    rows = real.legs[real.legs.leg_id.isin(earlier.index)]
    caught = real.connections(rows, -earlier.reindex(rows.leg_id).to_numpy())
    late_minutes = float(late["unseen"].clip(lower=0).sum())
    result = {
        "standing share of truck time (%)": float(100 * (learnt.wait_min + learnt.unload_min).sum() / learnt.total_min.sum()),
        "late trips in the test week": int((late["unseen"] > 0).sum()), "trips": len(unseen),
        "late hours in the test week": late_minutes / 60,
        "late minutes by kind (%)": (100 * kinds / kinds.sum()).round(1).to_dict(),
        "late minutes at the top 5 hubs (%)": float(100 * at_hubs.iloc[:5].sum() / kinds.sum()),
        "avoidable standing hours": float(by_hub.sum() / 60),
        "avoidable standing at the five (%)": float(100 * by_hub.reindex(five).sum() / by_hub.sum()),
        "handed on per late minute": overall,
        "one hour late: connections missed (%)": 100 * average(hour.lost > 0, hour.weight),
        "one hour late: hours lost if missed": average(hour.lost[hour.lost > 0], hour.weight[hour.lost > 0]) / 60,
        "the five": [hubs.label[h] for h in five], "the three": [hubs.label[h] for h in plans[3]],
        "truck hours saved in the test week": float(minutes.to_numpy().sum() / 60),
        "truck hours saved (%)": float(100 * minutes.to_numpy().sum() / 60 / truck_hours),
        "loads that catch an earlier truck (%)": 100 * average(caught.lost < 0, caught.weight),
        "parcel hours gained per truck hour": float(-(caught.weight * caught.lost).sum() / minutes.to_numpy().sum()),
        "plans": table_.round(2).to_dict("records"),
    }  # fmt: skip
    return result


def neighbours(legs: pd.DataFrame, hubs: pd.DataFrame, names: list[str]) -> dict[str, np.ndarray]:
    """Three answers to the question who a hub's neighbours are."""
    where = hubs.reindex(names)
    lat, lon = (where[c].fillna(where[c].median()).to_numpy(float) for c in ("lat", "lon"))
    z = pd.read_parquet(settings.ARTIFACTS / "node2vec.parquet").reindex(names)
    k = min(8, len(names) // 3)
    return {
        "the trucks": spatial.by_trucks(legs, names),
        "the map": spatial.by_nearness(road_distance(lat, lon), k),
        "Node2Vec": spatial.by_nearness(company_distance(z.to_numpy()), k),
    }


def spread() -> dict:
    """Spatial econometrics: how lateness moves between hubs, what a late minute becomes, and what repairs save elsewhere."""
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
        hubs = db.execute("select * from hubs").df().set_index("hub")
    learnt = legs[legs.split == "train"].reset_index(drop=True)
    out: dict = {"habits": {}, "nights": {}}

    # what a hub is like, over all weeks: Moran's I and the SAR model
    sent = learnt.origin.value_counts()
    names = sorted(sent[sent >= 5].index)
    around = neighbours(learnt, hubs, names)
    size = np.log(sent[names].to_numpy(float))[:, None]
    for what, y in (("slow roads", np.log(learnt.drive_min / learnt.map_min)), ("waiting", np.log1p(learnt.wait_min))):
        left = pd.Series(y.to_numpy() - Smooth().fit(learnt, y.to_numpy()).predict(learnt))
        habit = left.groupby(learnt.origin).mean()[names].to_numpy()
        for who, w in around.items():
            (i, p), fit = spatial.moran(habit, w), spatial.sar(habit, size, w)
            home, away = fit.effects(0)
            out["habits"][f"{what}, {who}"] = {
                "Moran": i, "p": p, "rho": fit.rho, "se": fit.se, "loglik": fit.loglik, "size, at home": home,
                "size, elsewhere": away, "robust": spatial.lagrange(habit, size, w),
            }  # fmt: skip

    # what a night does: the dynamic model
    usual = critical_path.usual_clock(learnt)
    table, trucks = spatial.nights(learnt, usual)
    names = list(table.index)
    out["hubs"] = len(names)
    if len(names) < 30:
        log.warning("Only %d hubs run to a clock on most nights. That's too few to follow an echo.", len(names))
        return out
    around = neighbours(learnt, hubs, names)
    kinds = {who: spatial.dynamic(table, w) for who, w in around.items()}
    kinds["the trucks, reversed"] = spatial.dynamic(table, spatial.reversed_(learnt, names))
    later, later_trucks = spatial.nights(legs, usual, hubs=names)
    unseen = later.columns >= evaluate.test_start(legs).normalize() - pd.Timedelta(days=1)
    kinds["the trucks, last week"] = spatial.dynamic(later.loc[:, unseen], around["the trucks"])
    for who, e in kinds.items():
        out["nights"][who] = {
            "rho": e.rho, "rho se": e.fit.se, "phi": e.phi, "phi se": float(e.fit.coef_se[0]), "eta": e.eta,
            "eta se": float(e.fit.coef_se[1]), "loglik": e.fit.loglik, "without neighbours": e.fit.nothing,
        }  # fmt: skip
    echo, last = kinds["the trucks"], kinds["the trucks, last week"]
    up, down = spatial.both_ways(table, echo.fit.w, kinds["the trucks, reversed"].fit.w)
    held = spatial.waits(learnt, usual, [(-180, 0), (0, 180)])

    # the impulse response, in minutes of trucks
    n = trucks.sum(axis=1).to_numpy() / trucks.shape[1]
    response = echo.response(4, np.eye(len(names)) * 1.0)
    by_night = np.einsum("i,hik->h", n, response) / n.sum()
    many = echo.multiplier(n)
    rng = np.random.default_rng(settings.SEED)
    draws = [average(echo.like(rng).multiplier(n), n) for _ in range(200)]
    out |= {
        "nights of the file": table.shape[1], "with the trucks": up, "against the trucks": down,
        "waits for trucks due before": held.iloc[0].tolist(), "waits for trucks due after": held.iloc[1].tolist(),
        "echo by night": by_night.tolist(), "multiplier": average(many, n),
        "multiplier range": np.quantile(draws, [0.025, 0.975]).tolist(), "multiplier, last week": average(last.multiplier(n), n),
        "same night (%)": float(100 * by_night[0] / average(many, n)),
    }  # fmt: skip
    np.savez_compressed(
        settings.ARTIFACTS / "echo.npz", hubs=np.array(names), w=echo.fit.w, trucks=n, multiplier=many,
        rho=echo.rho, phi=echo.phi, eta=echo.eta,
    )  # fmt: skip

    # the unseen week again, had the hubs of the plan been repaired
    judged = pd.read_parquet(settings.ARTIFACTS / "hubs.parquet")
    chosen = [h for h in judged.index[judged.chosen] if h in names]
    week, load = later.loc[:, unseen], later_trucks.loc[:, unseen].to_numpy()
    cut = 1 - np.exp(-0.5 * judged.wait_min)
    late = lambda t: np.maximum(t.to_numpy(), 0) * load / 60  # noqa: E731  truck hours
    before, inside = late(week), np.isin(names, chosen)
    after = late(echo.replay(week, cut[chosen]))
    own = trucks.to_numpy() / 60  # and the hubs that the impulse response itself would choose, on the training nights
    alone = {h: float((np.maximum(table, 0) * own - np.maximum(echo.replay(table, cut[[h]]), 0) * own).to_numpy().sum())
             for h in judged.index if h in names}  # fmt: skip
    rivals = sorted(alone, key=alone.get, reverse=True)[: len(chosen)]
    at_home = pd.Series(before.sum(axis=1), names)
    out["repaired"] = {
        "hubs": [hubs.label[h] for h in chosen], "multipliers": {hubs.label[h]: float(many[names.index(h)]) for h in chosen},
        "late truck hours": float(before.sum()), "late truck hours at the five": float(at_home[chosen].sum()),
        "saved at the five": float((before - after)[inside].sum()),
        "saved elsewhere": float((before - after)[~inside].sum()),
        "the echo would choose": [hubs.label[h] for h in rivals],
        "saved by its choice": float((before - late(echo.replay(week, cut[rivals]))).sum()),
    }  # fmt: skip
    return out


def spillover(judged: pd.DataFrame, plans: dict[str, list[str]]) -> pd.DataFrame:
    """Late truck hours that each plan (row) would have taken off the unseen week at every hub (column)."""
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
    kept = np.load(settings.ARTIFACTS / "echo.npz")
    names = list(kept["hubs"])
    fit = spatial.Fit(
        float(kept["rho"]), 0.0, np.array([kept["phi"], kept["eta"]]), np.zeros(2), 0.0, 0.0, 0.0, kept["w"]
    )
    echo = spatial.Echo(fit, names)
    usual = critical_path.usual_clock(legs[legs.split == "train"].reset_index(drop=True))
    later, trucks = spatial.nights(legs, usual, hubs=names)
    week = later.loc[:, later.columns >= evaluate.test_start(legs).normalize() - pd.Timedelta(days=1)]
    load = trucks[week.columns].to_numpy() / 60
    before = np.maximum(week.to_numpy(), 0) * load
    cut = (1 - np.exp(-0.5 * judged.wait_min)).reindex(names).dropna()
    out = {}
    for plan, hubs in plans.items():
        after = np.maximum(echo.replay(week, cut[cut.index.isin(hubs)]).to_numpy(), 0) * load
        out[plan] = (before - after).sum(axis=1)
    return pd.DataFrame(out, index=names).T


def average(values, weights) -> float:
    """A weighted average that is 0 when there is nothing to average."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    return float((values * weights).sum() / weights.sum()) if weights.sum() > 0 else 0.0


def build() -> dict:
    checks = warehouse.build()
    return {"rules checked": len(checks), "legs that break one": int(checks.broken.sum())}


def run(step: str, workers: int = 4) -> None:
    """Do one step and keep what it found in reports/metrics.json."""
    log.info("%s ...", step)
    found = (
        place(workers)
        if step == "place"
        else {"build": build, "train": train, "test": test, "advantage": advantage, "decide": decide, "spread": spread}[
            step
        ]()
    )
    if found:
        path = settings.REPORTS / "metrics.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        path.write_text(json.dumps(old | {step: found}, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info("%s done", step)
