"""Where is each hub? Run once; the result is kept in data/reference/hub_locations.csv.

A hub's code usually contains its postcode (IND388121AAA -> 388121), and GeoNames gives a position
for most Indian postcodes. Some codes have no postcode and some are wrong by more than 100 km.
The trip data helps: it records the straight-line distance of every leg. So each hub is moved to
the spot that agrees best with its distances to its neighbours, while staying near its postcode
unless the distances clearly say otherwise. This is how a phone finds itself from cell towers.

    python scripts/locate_hubs.py path/to/IN.txt      (from https://download.geonames.org/export/zip/IN.zip)

Postcode positions: GeoNames, CC BY 4.0, https://www.geonames.org
"""

import sys

import numpy as np
import pandas as pd
from promise_engine import settings, warehouse
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

KM = 111.2  # one degree of latitude


def starting_points(hubs: pd.DataFrame, postcodes: pd.DataFrame) -> pd.DataFrame:
    """Postcode first, then other hubs in the same city, then the middle of the state."""
    known = postcodes.groupby("postcode")[["lat", "lon"]].median()
    hubs = hubs.assign(postcode=hubs.hub.str[3:9]).join(known, on="postcode")
    hubs["trust_km"] = np.where(hubs.lat.notna(), 12.0, np.nan)
    for keys, km in ((["city", "state"], 25.0), (["state"], 250.0)):
        middle = hubs.groupby(keys)[["lat", "lon"]].transform("median")
        fill = hubs.lat.isna() & middle.lat.notna()
        hubs.loc[fill, ["lat", "lon"]] = middle[fill]
        hubs.loc[fill, "trust_km"] = km
    hubs["trust_km"] = hubs.trust_km.fillna(600.0)
    return hubs.fillna({"lat": 22.0, "lon": 79.0})


def distance(lat, lon, a, b):
    """Kilometres between hubs a and b, and the step in each direction."""
    east = KM * np.cos(np.radians((lat[a] + lat[b]) / 2))
    dy, dx = (lat[b] - lat[a]) * KM, (lon[b] - lon[a]) * east
    return np.hypot(dx, dy) + 1e-6, dx, dy, east


def locate(hubs: pd.DataFrame, a, b, km, weight) -> np.ndarray:
    n, start = len(hubs), hubs[["lat", "lon"]].to_numpy().T.ravel()
    scale = np.maximum(2.0, 0.02 * km) / weight
    trust = hubs.trust_km.to_numpy()
    e0 = KM * np.cos(np.radians(hubs.lat.to_numpy()))
    rows = np.arange(len(a))

    def misfit(p):
        d, *_ = distance(p[:n], p[n:], a, b)
        return np.concatenate([(d - km) / scale, (p[:n] - start[:n]) * KM / trust, (p[n:] - start[n:]) * e0 / trust])

    def slope(p):
        d, dx, dy, east = distance(p[:n], p[n:], a, b)
        gy, gx = dy * KM / d / scale, dx * east / d / scale
        i = np.concatenate([rows, rows, rows, rows, len(a) + np.arange(2 * n)])
        j = np.concatenate([b, a, n + b, n + a, np.arange(2 * n)])
        v = np.concatenate([gy, -gy, gx, -gx, KM / trust, e0 / trust])
        return coo_matrix((v, (i, j)), shape=(len(a) + 2 * n, 2 * n)).tocsr()

    # soft_l1 lets a few impossible distances (or postcodes) be wrong without dragging everything along
    return least_squares(misfit, start, jac=slope, loss="soft_l1", tr_solver="lsmr", max_nfev=300).x


def main(postcode_file: str) -> None:
    with warehouse.connect() as db:
        hubs = db.execute("select hub, label, city, state from hubs order by hub").df()
        pairs = db.execute(
            "select origin, destination, median(straight_km) as km, count(*) as n from legs group by all"
        ).df()
    postcodes = pd.read_csv(
        postcode_file,
        sep="\t",
        header=None,
        usecols=[1, 9, 10],
        names=["postcode", "lat", "lon"],
        dtype={1: str, "postcode": str},
    )
    hubs = starting_points(hubs, postcodes)
    index = pd.Series(range(len(hubs)), hubs.hub)
    a, b, km = index[pairs.origin].to_numpy(), index[pairs.destination].to_numpy(), pairs.km.to_numpy()
    before = np.abs(distance(hubs.lat.to_numpy(), hubs.lon.to_numpy(), a, b)[0] - km)
    p = locate(hubs, a, b, km, np.sqrt(np.minimum(pairs.n.to_numpy(), 9)) / 3 + 0.5)
    n = len(hubs)
    after = np.abs(distance(p[:n], p[n:], a, b)[0] - km)
    print(
        f"Distance error, median and 90%: {np.median(before):.1f} and {np.quantile(before, 0.9):.0f} km before, "
        f"{np.median(after):.1f} and {np.quantile(after, 0.9):.0f} km after"
    )
    out = hubs.assign(lat=p[:n].round(3), lon=p[n:].round(3))[["hub", "lat", "lon"]]
    settings.REFERENCE.mkdir(parents=True, exist_ok=True)
    out.to_csv(settings.REFERENCE / "hub_locations.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main(sys.argv[1])
