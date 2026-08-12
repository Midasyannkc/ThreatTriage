"""
generate_data.py

Generates synthetic security alert data (network/endpoint alerts with free-
text log messages) for alert triage classification and investigation.
No real network or incident data is used anywhere in this project.

Usage:
    python src/generate_data.py --rows 20000 --out data/alerts.csv
"""
import argparse
import numpy as np
import pandas as pd

ALERT_TYPES = {
    "port_scan": {
        "template": "Multiple connection attempts from {src_ip} to {n_ports} ports on {dst_ip} within 60 seconds",
        "base_severity": 0.25,
    },
    "brute_force": {
        "template": "{n_attempts} failed authentication attempts for user {user} from {src_ip} in the last 5 minutes",
        "base_severity": 0.45,
    },
    "malware_beacon": {
        "template": "Recurring outbound connection from {src_ip} to {dst_ip} on port {port} every {interval}s, matches known C2 beaconing interval",
        "base_severity": 0.85,
    },
    "dns_tunneling": {
        "template": "Abnormally high DNS query volume ({n_queries} queries/min) with high-entropy subdomains from {src_ip} to {dst_ip}",
        "base_severity": 0.75,
    },
    "data_exfil": {
        "template": "{data_mb}MB outbound transfer from {src_ip} to external host {dst_ip} outside business hours",
        "base_severity": 0.80,
    },
    "impossible_travel": {
        "template": "User {user} authenticated from {src_ip} then from a second location {geo_distance}km away within {interval} minutes",
        "base_severity": 0.55,
    },
}

USERS = ["jsmith", "mchen", "rpatel", "svc_backup", "admin", "kjohnson", "svc_deploy"]


def gen_ip(rng, internal=True):
    if internal:
        return f"10.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}"
    return f"{rng.integers(1, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}"


def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    alert_types = list(ALERT_TYPES.keys())

    records = []
    for i in range(rows):
        alert_type = str(rng.choice(alert_types))
        cfg = ALERT_TYPES[alert_type]
        base_sev = cfg["base_severity"]

        src_ip = gen_ip(rng, internal=True)
        dst_ip = gen_ip(rng, internal=rng.random() > 0.6)
        asset_criticality = str(rng.choice(["low", "medium", "high", "crown_jewel"], p=[0.4, 0.35, 0.2, 0.05]))
        off_hours = bool(rng.random() < 0.3)
        step_minute = int(rng.integers(0, 60 * 24 * 14))  # 14 days of minute-level steps

        text = cfg["template"].format(
            src_ip=src_ip,
            dst_ip=dst_ip,
            n_ports=int(rng.integers(5, 500)),
            n_attempts=int(rng.integers(5, 200)),
            user=str(rng.choice(USERS)),
            port=int(rng.choice([443, 8443, 53, 4444, 8080])),
            interval=int(rng.integers(30, 600)),
            n_queries=int(rng.integers(50, 2000)),
            data_mb=int(rng.integers(10, 5000)),
            geo_distance=int(rng.integers(500, 12000)),
        )

        criticality_bump = {"low": 0.0, "medium": 0.05, "high": 0.15, "crown_jewel": 0.3}[asset_criticality]
        hours_bump = 0.1 if off_hours else 0.0
        logit_true_positive = (
            -0.5
            + (base_sev - 0.5) * 3
            + criticality_bump * 2
            + hours_bump
            + rng.normal(0, 0.6)
        )
        prob_tp = 1 / (1 + np.exp(-logit_true_positive))
        is_true_positive = int(rng.random() < prob_tp)

        records.append({
            "alert_id": f"A{i:08d}",
            "step_minute": step_minute,
            "alert_type": alert_type,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "asset_criticality": asset_criticality,
            "off_hours": int(off_hours),
            "alert_text": text,
            "is_true_positive": is_true_positive,
        })

    df = pd.DataFrame(records).sort_values("step_minute").reset_index(drop=True)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/alerts.csv")
    args = parser.parse_args()

    df = generate(args.rows, args.seed)
    df.to_csv(args.out, index=False)
    rate = df["is_true_positive"].mean()
    print(f"Wrote {len(df):,} rows to {args.out} (true-positive rate: {rate:.1%})")
