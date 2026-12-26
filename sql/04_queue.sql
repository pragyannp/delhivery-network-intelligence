-- 04_queue.sql   How many other trucks were standing at the hub when this one was scanned in?
-- They had started before it and had not left yet.
select a.leg_id, count(b.leg_id) as trucks_waiting
from legs a
left join legs b
  on b.origin = a.origin and b.started_at < a.started_at and b.departed_at > a.started_at
group by a.leg_id
order by a.leg_id;
