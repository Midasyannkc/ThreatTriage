"""
spark_features.py

PySpark job: Bronze -> Silver feature engineering for security alert data.
Computes entity-correlation features (how many alerts a source IP has
triggered recently) that are expensive to compute row-by-row but
straightforward as a windowed Spark aggregation at scale.

Usage:
    python src/spark_features.py --input data/alerts.csv --output data/features.parquet
"""
import argparse
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def build_spark(app_name: str = "ThreatTriageFeatureEngineering") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def engineer_features(df):
    """
    Adds correlation and risk features:
      - src_ip_alert_count_60min: how many alerts this source IP triggered
        in the trailing 60 minutes (entity correlation, a core SOC signal)
      - dst_ip_is_external: heuristic based on RFC1918 prefix
      - is_high_value_asset: asset_criticality in {high, crown_jewel}
      - risk_type_weight: a documented base-risk weight per alert type,
        used as a Spark-computed feature the model consumes alongside the
        text signal from the Hugging Face classifier
    """
    high_risk_types = ["malware_beacon", "dns_tunneling", "data_exfil"]

    w = (
        Window.partitionBy("src_ip")
        .orderBy("step_minute")
        .rangeBetween(-60, 0)
    )
    df = df.withColumn("src_ip_alert_count_60min", F.count("alert_id").over(w))

    df = (
        df.withColumn(
            "dst_ip_is_external",
            (~F.col("dst_ip").startswith("10.")).cast("int"),
        )
        .withColumn(
            "is_high_value_asset",
            F.col("asset_criticality").isin(["high", "crown_jewel"]).cast("int"),
        )
        .withColumn(
            "risk_type_weight",
            F.when(F.col("alert_type").isin(high_risk_types), F.lit(0.8)).otherwise(F.lit(0.3)),
        )
    )
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/alerts.csv")
    parser.add_argument("--output", type=str, default="data/features.parquet")
    args = parser.parse_args()

    spark = build_spark()
    raw = spark.read.option("header", True).option("inferSchema", True).csv(args.input)
    enriched = engineer_features(raw)
    enriched.write.mode("overwrite").parquet(args.output)

    total = enriched.count()
    tp = enriched.filter(F.col("is_true_positive") == 1).count()
    print(f"Wrote {total:,} feature rows ({tp:,} true positives) to {args.output}")
    spark.stop()


if __name__ == "__main__":
    main()
