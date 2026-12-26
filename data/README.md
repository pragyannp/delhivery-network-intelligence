# The data

**The original file is not in this repository.** It is `delivery_data.csv`, the public Delhivery trip data that is widely used for case studies (144,867 rows, 24 columns, 12 September to 3 October 2018). I couldn't confirm its licence, so I don't pass it on.

To rebuild the results, download it (search Kaggle for "Delhivery delivery_data.csv") and put it here, as it is or gzipped:

    data/raw/delivery_data.csv        or        data/raw/delivery_data.csv.gz

`python -m network_intelligence build` reads it, checks nine rules (`sql/03_data_checks.sql`), and stops with a clear message if one fails.

## How I read the columns

The file has no official description. This is my reading, and the check behind it.

| Column | Meaning used here | Check |
|---|---|---|
| `od_start_time`, `od_end_time` | Scanned in at the origin, scanned out at the destination | Their gap equals `start_scan_to_end_scan` |
| `cutoff_timestamp` | When this snapshot was taken | |
| `actual_time` | Driving minutes **still to go** at that moment | Snapshot time + `actual_time` gives the same arrival for every row of a leg, to within a minute (24,443 legs) |
| `osrm_time`, `osrm_distance` | What the map (OSRM) says for the same stretch | |
| `route_type` | FTL: one full truck. Carting: small trucks | |
| `data` | The file's own split: the last week is `test` | |

## What is in the repository

`reference/hub_locations.csv`: about where the hubs are. Made by `scripts/locate_hubs.py` from the postcode in each hub's code (GeoNames, CC BY 4.0) and the road distances between hubs. Positions are estimates, good to about a kilometre for most hubs, and good enough for maps and for asking which hubs are near each other.
