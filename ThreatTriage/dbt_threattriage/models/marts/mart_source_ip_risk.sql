-- Entity rollup: the table a SOC analyst queries to see which source IPs
-- are generating the highest cumulative risk right now.

select
    src_ip,
    count(*)                                         as total_alerts,
    sum(is_true_positive)                             as confirmed_true_positives,
    round(avg(priority_score), 1)                     as avg_priority_score,
    max(priority_score)                               as max_priority_score,
    max(src_ip_alert_count_60min)                     as peak_alert_velocity_60min,
    sum(case when asset_criticality = 'crown_jewel' then 1 else 0 end) as crown_jewel_alert_count
from {{ ref('fct_alerts') }}
group by src_ip
order by avg_priority_score desc
