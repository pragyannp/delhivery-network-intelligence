"""Every path and every choice a person might want to change, in one place."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("NETWORK_HOME", Path(__file__).resolve().parents[2]))
SQL = ROOT / "sql"
RAW = Path(os.environ.get("NETWORK_RAW", ROOT / "data" / "raw"))
REFERENCE = ROOT / "data" / "reference"
ARTIFACTS = Path(os.environ.get("NETWORK_ARTIFACTS", ROOT / "artifacts"))
REPORTS = Path(os.environ.get("NETWORK_REPORTS", ROOT / "reports"))
WAREHOUSE = ARTIFACTS / "warehouse.duckdb"

SEED = 7

# Training legs from the first days have almost no history to learn from, so they only serve as history.
WARM_UP_DAYS = 3


# Rolling validation: learn from every day before the date, test on the next days. The test week stays shut.
VALIDATION_STARTS = ("2018-09-19", "2018-09-21", "2018-09-23", "2018-09-25")
VALIDATION_DAYS = 2

# The dates at which the place models are learnt anew. The last one is the evening before the test week.
CUTS = ("2018-09-15", "2018-09-17", "2018-09-19", "2018-09-21", "2018-09-23", "2018-09-25", "2018-09-27")

# One minute late costs as much as this many minutes of promising too long. A business choice, not a fact.
LATE_COST = 4.0

# A hub is only considered for repair if it sent out this many trucks. With fewer, one unlucky truck decides.
ENOUGH_TRUCKS = 20
BREACH = 1.2  # the SLA in the brief: a truck may take a fifth longer than the map

# How sure a promise should be. With a late minute four times as bad as a minute of promising too long, 80% is best.
PROMISES = (0.5, 0.8, 0.9, 0.95)
PROMISE = LATE_COST / (LATE_COST + 1)
