import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NETWORK_ARTIFACTS"] = tempfile.mkdtemp(prefix="network-test-")  # before the package is imported
os.environ["NETWORK_REPORTS"] = tempfile.mkdtemp(prefix="network-test-reports-")
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import pytest  # noqa: E402

from network_intelligence import pipeline, settings, warehouse  # noqa: E402
from small_data import make, places  # noqa: E402


@pytest.fixture(scope="session")
def small(tmp_path_factory):
    """The whole pipeline, on an invented company with twelve hubs."""
    raw, truth = make()
    path = tmp_path_factory.mktemp("raw") / "delivery_data.csv"
    raw.to_csv(path, index=False)
    warehouse.build(path, places=places(tmp_path_factory.mktemp("places")))
    how = {"p": 1.0, "q": 0.5, "size": 8, "walks_per_hub": 5, "length": 20, "window": 4, "weight": "even"}
    settings.REPORTS.mkdir(parents=True, exist_ok=True)
    (settings.REPORTS / "node2vec_training.json").write_text(json.dumps({"winner": how}), encoding="utf-8")
    with warehouse.connect() as db:
        legs = warehouse.legs(db)
    pipeline.embed(legs[legs.split == "train"]).to_parquet(settings.ARTIFACTS / "node2vec.parquet")
    for cut in pipeline.CUTS:
        pipeline.place_at(cut, ("map and network",))
    return raw, truth


@pytest.fixture(scope="session")
def found(small):
    return {step: getattr(pipeline, step)() for step in ("train", "test", "advantage", "decide", "spread")}


@pytest.fixture(scope="session")
def db(small):
    with warehouse.connect() as connection:
        yield connection


@pytest.fixture(scope="session")
def legs(db):
    return warehouse.legs(db)
