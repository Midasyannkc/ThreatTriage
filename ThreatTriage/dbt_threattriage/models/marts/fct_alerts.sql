-- Fact table: one row per alert with a governed composite priority score
-- combining structured Spark features. This score is what the LLM
-- investigation agent uses to decide which alerts warrant an automated
-- investigation summary.

select
    alert_id,
    step_minute,
    alert_type,
    src_ip,
    dst_ip,
    asset_criticality,
    off_hours,
    alert_text,
    src_ip_alert_count_60min,
    dst_ip_is_external,
    is_high_value_asset,
    risk_type_weight,
    is_true_positive,
    round(
        risk_type_weight * 40
        + is_high_value_asset * 25
        + off_hours * 10
        + dst_ip_is_external * 10
        + least(src_ip_alert_count_60min, 10) * 1.5
    , 1) as priority_score
from {{ ref('stg_alerts') }}
