-- Staging layer: light cleaning and renaming only, no business logic.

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
    is_true_positive
from raw.alerts
