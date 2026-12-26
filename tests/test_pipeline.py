"""The whole way from a raw file to a decision, on an invented company whose truth we know."""

import numpy as np
import pandas as pd
import pytest

from network_intelligence import audit, pipeline, settings, trips, warehouse
from network_intelligence.eta import Eta
from network_intelligence.place import Place


def test_the_sql_finds_the_true_phases(small, legs):
    _, truth = small
    d = legs.merge(truth, on=["trip_id", "origin", "destination"])
    assert len(d) == len(legs) == len(truth)
    for ours, real in (("wait_min", "wait"), ("drive_min", "drive"), ("unload_min", "unload")):
        assert np.abs(d[ours] - d[real]).max() <= 1.01


def test_a_broken_file_is_refused(small, tmp_path):
    raw, _ = small
    wrong = raw.assign(osrm_time=-1.0)
    wrong.to_csv(tmp_path / "delivery_data.csv", index=False)
    with pytest.raises(warehouse.DataProblem):
        warehouse.build(tmp_path / "delivery_data.csv", ":memory:")


def test_the_future_cannot_leak(db, legs):
    """Facts for a leg must not change when everything that happened later is altered."""
    asked = warehouse.leg_requests(legs.iloc[600:640])
    before = warehouse.make_features(db, asked)
    cut = asked.known_until.min()
    with warehouse.connect(":memory:", read_only=False) as other:
        changed = legs.assign(total_min=legs.total_min.where(legs.ended_at < cut, 99999.0))
        changed = changed.assign(wait_min=changed.wait_min.where(legs.ended_at < cut, 5555.0))
        other.register("changed", changed)
        other.execute("create table legs as select * from changed")
        first = asked[asked.known_until == cut]
        after = warehouse.make_features(other, first)
    kept = before[before.request_id.isin(first.request_id)].reset_index(drop=True)
    assert np.allclose(kept.to_numpy(float), after.to_numpy(float), equal_nan=True)


def test_the_place_models_come_back_from_disk_unchanged(small, legs, tmp_path):
    model = Place.load(pipeline.PLACE / f"{pipeline.CUTS[-1].date()}.npz")
    model.save(tmp_path / "again.npz")
    some = legs.sample(50, random_state=1)
    assert np.allclose(model.features(some), Place.load(tmp_path / "again.npz").features(some))


def test_the_model_beats_the_simple_rules_where_it_should(found):
    ladder = found["test"]["ladder"]
    ours = ladder["boosted trees with the network"]["mean error (min)"]
    assert ours < ladder["the map times a constant"]["mean error (min)"] * 0.7
    assert ladder["habits of similar roads (kriging)"]["mean error (min)"] < ladder["the map"]["mean error (min)"]


def test_promises_are_kept_about_as_often_as_promised(found):
    for share, kept in found["test"]["kept"].items():
        assert kept == pytest.approx(share, abs=0.12)


def test_a_trip_is_planned_leg_after_leg(found, db, legs):
    model, place = Eta.load(pipeline.MODEL), Place.load(pipeline.PLACE / f"{pipeline.CUTS[-1].date()}.npz")
    of = legs[legs.legs_in_trip == 3].iloc[-30:]
    points = trips.plan(db, model, place, of)
    assert list(points.index) == list(of.index) and points.notna().all().all()
    assert (points.a <= points.m).all() and (points.m <= points.b).all()


def test_the_decision_says_what_it_would_save(found):
    d = found["decide"]
    plans = [p for p in d["plans"] if p["rule"] == "best plan" and p["days"] == "seen"]
    saved = [p["late minutes avoided (%)"] for p in plans]
    assert saved == sorted(saved)  # more hubs never save less
    assert sum(d["late minutes by kind (%)"].values()) == pytest.approx(100, abs=0.3)
    assert (settings.ARTIFACTS / "hubs.parquet").exists()


def test_the_spatial_step_stops_when_there_is_too_little_to_follow(found):
    s = found["spread"]
    assert len(s["habits"]) == 6 and all(-1 < h["rho"] < 1 for h in s["habits"].values())
    assert s["hubs"] < 30 and not s["nights"]  # the invented company has twelve hubs


def test_the_audit_adds_up(legs):
    hubs = audit.hubs(legs)
    assert hubs.breach_share.sum() == pytest.approx(1) and hubs.flow_importance.sum() == pytest.approx(1)
    assert hubs.centrality.between(0, 1).all() and hubs.breach_rate.between(0, 1).all()
    apart = legs[legs.origin != legs.destination]
    assert hubs.flow.sum() == 2 * len(apart)


def test_the_embedding_keeps_who_is_alike():
    z = pd.DataFrame(np.random.default_rng(3).normal(size=(30, 8)))
    small = audit.embedding(z, 8)
    before, after = (np.linalg.norm(a[:, None] - a[None], axis=2) for a in (z.to_numpy(), small.to_numpy()))
    assert np.allclose(before, after)  # turned, never stretched


def test_every_rung_of_the_advantage_is_judged_on_the_same_legs(found):
    windows = found["advantage"]["windows"]
    assert len(windows) == 3
    for window in windows.values():
        assert len(window["models"]) == 4 and window["legs"] > 0
        assert all(0 < m["mean error (min)"] < 1e4 for m in window["models"].values())
