"""The data warehouse: one DuckDB file, built by the SQL files in sql/.

DuckDB is a database that lives in a single file, like SQLite, but is built for analysis:
it turns 145,000 snapshots into 26,000 legs in about a second.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import settings

RAW_COLUMNS = {
    "data", "trip_uuid", "route_schedule_uuid", "route_type", "source_center", "source_name",
    "destination_center", "destination_name", "od_start_time", "od_end_time", "start_scan_to_end_scan",
    "cutoff_timestamp", "actual_distance_to_destination", "actual_time", "osrm_time", "osrm_distance",
}  # fmt: skip
REQUEST_COLUMNS = [
    "request_id",
    "route_id",
    "origin",
    "destination",
    "truck_type",
    "map_min",
    "map_km",
    "leg_no",
    "legs_in_trip",
    "starts_at",
    "known_until",
]


class DataProblem(Exception):
    """The data broke a rule it must keep."""


def raw_file(folder: Path = settings.RAW) -> Path:
    for name in ("delivery_data.csv.gz", "delivery_data.csv"):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"Put delivery_data.csv into {folder}. data/README.md says where to get it.")


def connect(path: Path | str = settings.WAREHOUSE, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=read_only)


def run_sql(db: duckdb.DuckDBPyConnection, name: str) -> duckdb.DuckDBPyConnection:
    return db.execute((settings.SQL / name).read_text(encoding="utf-8"))


def build(
    raw: Path | None = None,
    path: Path | str = settings.WAREHOUSE,
    places: Path = settings.REFERENCE / "hub_locations.csv",
) -> pd.DataFrame:
    """Read the raw file, build the tables, and stop if the data breaks its promises."""
    raw = raw or raw_file()
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).unlink(missing_ok=True)
    with connect(path, read_only=False) as db:
        db.execute(
            "create temp view raw_snapshots as select * from read_csv(?, header = true)".replace(
                "?", f"'{raw.as_posix()}'"
            )
        )
        missing = RAW_COLUMNS - {row[0] for row in db.execute("describe raw_snapshots").fetchall()}
        if missing:
            raise DataProblem(f"The raw file has no column called {', '.join(sorted(missing))}.")
        run_sql(db, "01_legs.sql")
        if places.exists():
            db.execute(
                "create or replace table hubs as select h.*, p.lat, p.lon from hubs h "
                f"left join read_csv('{places.as_posix()}', header = true) p using (hub)"
            )
        checks = check(db)
    return checks


def check(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Test the data's promises. Raises DataProblem if one is broken."""
    result = run_sql(db, "03_data_checks.sql").df()
    broken = result[result.broken > result.allowed]
    if len(broken):
        raise DataProblem("; ".join(f"{r.rule}: {r.broken} legs" for r in broken.itertuples()))
    return result


def make_features(db: duckdb.DuckDBPyConnection, requests: pd.DataFrame) -> pd.DataFrame:
    """Everything known at `known_until` about each requested leg. Used for training, testing and serving alike."""
    asked = requests[REQUEST_COLUMNS]
    with db.cursor() as cur:  # a cursor of its own, so that two API calls can't mix up their tables
        cur.register("asked", asked)
        cur.execute("create or replace temp table requests as select * from asked")
        script = (settings.SQL / "02_features.sql").read_text(encoding="utf-8")
        cur.execute(script.replace("create or replace table features", "create or replace temp table features"))
        # DuckDB averages on several threads, so the sixteenth digit changes from run to run. Rounded, the model is the same every time.
        return cur.execute("select * from features order by request_id").df().round(9)


def leg_requests(legs: pd.DataFrame) -> pd.DataFrame:
    """Ask about legs as a planner would the night before: history stops at midnight before the start."""
    out = legs.rename(columns={"leg_id": "request_id", "started_at": "starts_at"})
    return out.assign(known_until=out.starts_at.dt.normalize())[REQUEST_COLUMNS]


def legs(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return db.execute("select * from legs order by leg_id").df()
