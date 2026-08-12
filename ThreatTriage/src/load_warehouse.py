"""
load_warehouse.py

Loads the Spark feature output into the warehouse layer dbt models sit on
top of. Locally this is a DuckDB file; in production this is a Snowflake
load, with only this loader file changing.

Usage:
    python src/load_warehouse.py --input data/features.parquet --db warehouse/threattriage.duckdb
"""
import argparse
import os
import duckdb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/features.parquet")
    parser.add_argument("--db", type=str, default="warehouse/threattriage.duckdb")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.db), exist_ok=True)
    con = duckdb.connect(args.db)
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw.alerts AS
        SELECT * FROM read_parquet('{args.input}')
    """)
    count = con.execute("SELECT COUNT(*) FROM raw.alerts").fetchone()[0]
    print(f"Loaded {count:,} rows into raw.alerts in {args.db}")
    con.close()


if __name__ == "__main__":
    main()
