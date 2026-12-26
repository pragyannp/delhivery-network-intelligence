-- 01_legs.sql   From truck snapshots to one row per leg.
--
-- A row of the raw file is a snapshot of a moving truck: at `cutoff_timestamp` it still had
-- `actual_distance_to_destination` km and `actual_time` minutes to go. The snapshot with the
-- most minutes to go is therefore the moment the truck left, and
--     arrival = snapshot time + minutes still to go
-- is the same for every snapshot of a leg (checked in 03_data_checks.sql).
-- That splits the door-to-door time, which the raw file gives only as one number, into
--     total = wait before leaving + driving + unloading and scanning after arrival.

create or replace table legs as
with leg as (
    select
        trip_uuid                                       as trip_id,
        source_center                                   as origin,
        destination_center                              as destination,
        od_start_time                                   as started_at,
        any_value(route_schedule_uuid)                  as route_id,
        any_value(route_type)                           as truck_type,
        any_value(raw_snapshots.data)                   as split,
        any_value(od_end_time)                          as ended_at,
        any_value(start_scan_to_end_scan)               as total_min,
        min(cutoff_timestamp)                           as departed_at,
        max(actual_time)                                as drive_min,
        max(osrm_time)                                  as map_min,
        max(osrm_distance)                              as map_km,
        max(actual_distance_to_destination)             as straight_km,
        count(*)                                        as snapshots,
        max(epoch(cutoff_timestamp) + 60 * actual_time)
          - min(epoch(cutoff_timestamp) + 60 * actual_time) as arrival_spread_sec
    from raw_snapshots
    group by all
),
phases as (
    select *, greatest((epoch(departed_at) - epoch(started_at)) / 60, 0) as wait_min
    from leg
)
select
    row_number() over (order by started_at, trip_id, origin, destination)      as leg_id,
    trip_id, route_id, truck_type, origin, destination,
    row_number() over (partition by trip_id order by started_at, ended_at)     as leg_no,
    count(*)     over (partition by trip_id)                                   as legs_in_trip,
    started_at, departed_at, ended_at,
    map_min, map_km, straight_km,
    total_min, wait_min, drive_min,
    greatest(total_min - wait_min - drive_min, 0)                              as unload_min,
    snapshots, arrival_spread_sec,
    if(split = 'training', 'train', 'test')                                    as split
from phases;

-- A trip is complete when every leg starts the moment the one before it ends.
-- One trip in eight has a hole (a leg missing from the file); those are used to learn about
-- legs, but not to judge promises for whole trips.
create or replace table trips as
select
    trip_id,
    any_value(route_id)                                               as route_id,
    any_value(truck_type)                                             as truck_type,
    any_value(split)                                                  as split,
    count(*)                                                          as legs,
    min(started_at)                                                   as started_at,
    (epoch(max(ended_at)) - epoch(min(started_at))) / 60              as total_min,
    sum(map_min)                                                      as map_min,
    abs((epoch(max(ended_at)) - epoch(min(started_at))) / 60 - sum(total_min)) < 3 as is_complete
from legs
group by trip_id;

create or replace table hubs as
with named as (
    select source_center as hub, source_name as label from raw_snapshots
    union all
    select destination_center, destination_name from raw_snapshots
)
select
    hub,
    any_value(label)                                                  as label,
    regexp_extract(any_value(label), '^([^_ (]+)', 1)                 as city,
    regexp_extract(any_value(label), '\((.*)\)', 1)                   as state
from named
group by hub;
