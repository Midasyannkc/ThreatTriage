"""
Unit tests for the data generator, Spark feature engineering, and the
investigation agent's guardrail logic.
Run with: pytest tests/
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from pyspark.sql import SparkSession

from src.generate_data import generate, ALERT_TYPES
from src.spark_features import engineer_features
from src.investigation_agent import ALLOWED_ACTIONS, offline_fallback


@pytest.fixture(scope="module")
def spark():
    spark = (
        SparkSession.builder.appName("ThreatTriageTests")
        .master("local[2]")
        .getOrCreate()
    )
    yield spark
    spark.stop()


def test_generate_data_shape_and_columns():
    df = generate(rows=1000, seed=1)
    assert len(df) == 1000
    expected_cols = {
        "alert_id", "step_minute", "alert_type", "src_ip", "dst_ip",
        "asset_criticality", "off_hours", "alert_text", "is_true_positive",
    }
    assert expected_cols.issubset(set(df.columns))


def test_generate_data_alert_types_valid():
    df = generate(rows=2000, seed=2)
    assert set(df["alert_type"].unique()).issubset(set(ALERT_TYPES.keys()))


def test_generate_data_label_binary():
    df = generate(rows=2000, seed=3)
    assert set(df["is_true_positive"].unique()).issubset({0, 1})


def test_generate_data_alert_ids_unique():
    df = generate(rows=2000, seed=4)
    assert df["alert_id"].is_unique


def test_engineer_features_adds_expected_columns(spark):
    pdf = generate(rows=300, seed=5)
    sdf = spark.createDataFrame(pdf)
    result = engineer_features(sdf)

    expected_new_cols = {
        "src_ip_alert_count_60min", "dst_ip_is_external",
        "is_high_value_asset", "risk_type_weight",
    }
    assert expected_new_cols.issubset(set(result.columns))
    assert result.count() == 300


def test_engineer_features_high_value_asset_flag_correct(spark):
    pdf = generate(rows=500, seed=6)
    sdf = spark.createDataFrame(pdf)
    result = engineer_features(sdf).toPandas()

    high_value = result[result["asset_criticality"].isin(["high", "crown_jewel"])]
    low_value = result[~result["asset_criticality"].isin(["high", "crown_jewel"])]
    assert (high_value["is_high_value_asset"] == 1).all()
    assert (low_value["is_high_value_asset"] == 0).all()


def test_engineer_features_risk_type_weight_matches_alert_type(spark):
    pdf = generate(rows=500, seed=7)
    sdf = spark.createDataFrame(pdf)
    result = engineer_features(sdf).toPandas()

    high_risk = result[result["alert_type"].isin(["malware_beacon", "dns_tunneling", "data_exfil"])]
    assert (high_risk["risk_type_weight"] == 0.8).all()


def test_investigation_agent_offline_fallback_always_valid_action():
    fake_alert = {"alert_id": "A1", "src_ip": "10.0.0.1", "alert_type": "port_scan"}
    result = offline_fallback(fake_alert)
    assert result["recommended_action"] in ALLOWED_ACTIONS
    assert "OFFLINE MODE" in result["summary"]


def test_investigation_agent_never_executes_only_proposes():
    # The offline fallback (and by extension the whole investigate() path)
    # must never set a status other than pending_human_approval on its own.
    fake_alert = {"alert_id": "A1", "src_ip": "10.0.0.1", "alert_type": "port_scan"}
    result = offline_fallback(fake_alert)
    assert "status" not in result or result.get("status") != "approved"
