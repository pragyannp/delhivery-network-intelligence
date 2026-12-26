-- 02_features.sql   What was known before the truck set off.
--
-- Input:  a table `requests` (request_id, route_id, origin, destination, truck_type, map_min, map_km,
--         leg_no, legs_in_trip, starts_at, known_until). route_id may be empty: then the road's record has to do.
-- Output: a table `features`, one row per request.
--
-- The rule that keeps the model honest: only legs that had ENDED before `known_until` may be
-- used. Training, testing, the simulation and the live API all run this same file, so a number
-- can't mean one thing in the notebook and another in production.

create or replace temp table corridor_past as
select
    r.request_id,
    ln(h.total_min / h.map_min)                                       as slowness,
    ln(h.drive_min / h.map_min)                                       as drive_slowness,
    h.wait_min, h.unload_min, h.ended_at,
    -- Minutes from this start to the clock time at which that earlier truck left.
    -- Trucks leave in waves, so this is close to the wait to expect. (-240 to +1200 minutes)
    (date_part('hour', h.departed_at) * 60 + date_part('minute', h.departed_at)
     - date_part('hour', r.starts_at) * 60 - date_part('minute', r.starts_at) + 240 + 1440)::int % 1440 - 240 as until_wave,
    -- Did that earlier truck start at a similar time of day (within two hours)?
    abs((date_part('hour', h.started_at) * 60 + date_part('minute', h.started_at)
     - date_part('hour', r.starts_at) * 60 - date_part('minute', r.starts_at) + 720 + 1440)::int % 1440 - 720) <= 120 as same_clock,
    row_number() over (partition by r.request_id order by h.ended_at desc) as how_recent
from requests r
join legs h
  on h.origin = r.origin and h.destination = r.destination and h.ended_at < r.known_until;

create or replace temp table corridor_features as
select
    request_id,
    count(*)                                                          as corridor_runs,
    median(slowness)                                                  as corridor_slowness,
    quantile_cont(slowness, 0.9)                                      as corridor_slowness_p90,
    stddev_samp(slowness)                                             as corridor_spread,
    avg(slowness) filter (how_recent <= 3)                            as corridor_slowness_last3,
    median(drive_slowness)                                            as corridor_drive_slowness,
    median(wait_min)                                                  as corridor_wait,
    median(unload_min)                                                as corridor_unload,
    median(until_wave)                                                as wave_gap,
    quantile_cont(until_wave, 0.25)                                   as wave_gap_p25,
    median(slowness) filter (same_clock)                              as clock_slowness,
    median(wait_min) filter (same_clock)                              as clock_wait,
    count(*) filter (same_clock)                                      as clock_runs
from corridor_past
group by request_id;

-- The recurring route itself: the same truck run, days before. PERT calls this a project one has done before.
create or replace temp table route_features as
with past as (
    select
        r.request_id,
        ln(h.total_min / h.map_min)                                   as slowness,
        h.wait_min, h.unload_min,
        (date_part('hour', h.departed_at) * 60 + date_part('minute', h.departed_at)
         - date_part('hour', r.starts_at) * 60 - date_part('minute', r.starts_at) + 240 + 1440)::int % 1440 - 240 as until_wave,
        row_number() over (partition by r.request_id order by h.ended_at desc) as how_recent
    from requests r
    join legs h
      on h.route_id = r.route_id and h.origin = r.origin and h.destination = r.destination and h.ended_at < r.known_until
)
select
    request_id,
    count(*)                                                          as route_runs,
    median(slowness)                                                  as route_slowness,
    quantile_cont(slowness, 0.1)                                      as route_slowness_p10,
    quantile_cont(slowness, 0.9)                                      as route_slowness_p90,
    avg(slowness) filter (how_recent <= 3)                            as route_slowness_last3,
    median(wait_min)                                                  as route_wait,
    median(unload_min)                                                as route_unload,
    median(until_wave)                                                as route_wave_gap
from past
group by request_id;

-- Hubs: how long trucks usually wait there, overall and around this hour of the day.
create or replace temp table origin_features as
with asked as (
    select distinct origin, known_until, date_part('hour', starts_at) as clock_hour from requests
)
select
    a.origin, a.known_until, a.clock_hour,
    count(*)                                                          as origin_runs,
    median(h.wait_min)                                                as origin_wait,
    median(h.wait_min) filter (abs((date_part('hour', h.started_at) - a.clock_hour + 36)::int % 24 - 12) <= 1) as origin_wait_this_hour,
    median(ln(h.drive_min / h.map_min))                               as origin_drive_slowness
from asked a
join legs h on h.origin = a.origin and h.ended_at < a.known_until
group by all;

create or replace temp table destination_features as
with asked as (select distinct destination, known_until from requests)
select
    a.destination, a.known_until,
    count(*)                                                          as destination_runs,
    median(h.unload_min)                                              as destination_unload,
    median(ln(h.drive_min / h.map_min))                               as destination_drive_slowness
from asked a
join legs h on h.destination = a.destination and h.ended_at < a.known_until
group by all;

create or replace table features as
select
    r.request_id,
    r.map_min,
    ln(r.map_min)                                                     as log_map_min,
    ln(r.map_km)                                                      as log_map_km,
    r.map_km / r.map_min * 60                                         as map_speed,
    (r.truck_type = 'FTL')::int                                       as is_ftl,
    date_part('hour', r.starts_at) + date_part('minute', r.starts_at) / 60 as start_hour,
    date_part('isodow', r.starts_at)                                  as weekday,
    r.leg_no, r.legs_in_trip,
    coalesce(c.corridor_runs, 0)                                      as corridor_runs,
    c.* exclude (request_id, corridor_runs),
    coalesce(t.route_runs, 0)                                         as route_runs,
    t.* exclude (request_id, route_runs),
    coalesce(o.origin_runs, 0)                                        as origin_runs,
    o.origin_wait, o.origin_wait_this_hour, o.origin_drive_slowness,
    coalesce(d.destination_runs, 0)                                   as destination_runs,
    d.destination_unload, d.destination_drive_slowness
from requests r
left join corridor_features c using (request_id)
left join route_features t using (request_id)
left join origin_features o
  on o.origin = r.origin and o.known_until = r.known_until and o.clock_hour = date_part('hour', r.starts_at)
left join destination_features d
  on d.destination = r.destination and d.known_until = r.known_until
order by r.request_id;
