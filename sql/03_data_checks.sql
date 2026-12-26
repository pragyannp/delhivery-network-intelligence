-- 03_data_checks.sql   The promises the data must keep before a model may see it.
-- Every row says how many legs break a rule and how many are allowed to.
select 'every leg has a map time, a distance and a total' as rule,
       count(*) filter (map_min is null or map_km is null or total_min is null) as broken, 0 as allowed from legs
union all
select 'times and distances are positive',
       count(*) filter (map_min <= 0 or map_km <= 0 or total_min <= 0 or drive_min <= 0), 0 from legs
union all
select 'all snapshots of a leg agree on the arrival time (within a minute)',
       count(*) filter (arrival_spread_sec > 61), 0 from legs
union all
select 'wait + driving + unloading adds up to the total (within two minutes)',
       count(*) filter (abs(wait_min + drive_min + unload_min - total_min) > 2), 0 from legs
union all
select 'a leg ends after it starts',
       count(*) filter (ended_at <= started_at), 0 from legs
union all
select 'no leg appears twice',
       count(*) - count(distinct (trip_id, origin, destination, started_at)), 0 from legs
union all
select 'no trip sits in both train and test',
       (select count(*) from (select trip_id from legs group by trip_id having count(distinct split) > 1)), 0
union all
select 'the training days come before the test days',
       (select count(*) from trips where split = 'train' and started_at > (select max(started_at) from trips where split = 'test')), 0
union all
select 'average speed is believable (under 120 km/h)',
       count(*) filter (map_km / (drive_min / 60) > 120), (0.002 * count(*))::int from legs;
