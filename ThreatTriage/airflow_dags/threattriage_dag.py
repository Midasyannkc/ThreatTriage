"""
threattriage_dag.py

Airflow DAG orchestrating the ThreatTriage pipeline:
  Spark feature engineering -> load warehouse -> dbt run -> dbt test
  -> HF classifier training -> investigation agent (writes proposals only,
     never auto-executes; human approval happens outside this DAG)

The investigation_agent task deliberately has no downstream "execute" task.
Approval is a separate, human-run step (approve_proposal.py), not part of
this DAG, so a scheduling bug can never result in an automated action being
taken without a person in the loop.
"""
from datetime import datetime, timedelta

from airflow import DAG
try:
    from airflow.providers.standard.operators.bash import BashOperator
except ImportError:
    from airflow.operators.bash import BashOperator

REPO_ROOT = "{{ var.value.get('threattriage_repo_root', '/opt/airflow/repo/ThreatTriage') }}"

default_args = {
    "owner": "security-data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

with DAG(
    dag_id="threattriage_pipeline",
    description="Alert triage pipeline: Spark -> warehouse -> dbt -> HF classifier -> LLM agent (proposals only)",
    default_args=default_args,
    schedule="@hourly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["threattriage", "security", "ai-agent"],
) as dag:

    spark_feature_engineering = BashOperator(
        task_id="spark_feature_engineering",
        bash_command=(
            f"cd {REPO_ROOT} && "
            "python3 src/spark_features.py "
            "--input data/alerts.csv "
            "--output data/features.parquet"
        ),
    )

    load_warehouse = BashOperator(
        task_id="load_warehouse",
        bash_command=(
            f"cd {REPO_ROOT} && "
            "python3 src/load_warehouse.py "
            "--input data/features.parquet "
            "--db warehouse/threattriage.duckdb"
        ),
    )

    dbt_run = BashOperator(
        task_id="dbt_run",
        bash_command=(
            f"cd {REPO_ROOT}/dbt_threattriage && "
            "DBT_PROFILES_DIR=. dbt run --target dev"
        ),
    )

    dbt_test = BashOperator(
        task_id="dbt_test",
        bash_command=(
            f"cd {REPO_ROOT}/dbt_threattriage && "
            "DBT_PROFILES_DIR=. dbt test --target dev"
        ),
    )

    train_hf_classifier = BashOperator(
        task_id="train_hf_classifier",
        bash_command=(
            f"cd {REPO_ROOT} && "
            "python3 src/train_hf_classifier.py "
            "--db warehouse/threattriage.duckdb "
            "--out-dir models/hf_classifier"
        ),
    )

    run_investigation_agent = BashOperator(
        task_id="run_investigation_agent",
        bash_command=(
            f"cd {REPO_ROOT} && "
            "python3 src/investigation_agent.py "
            "--db warehouse/threattriage.duckdb "
            "--threshold 60"
        ),
    )

    (
        spark_feature_engineering
        >> load_warehouse
        >> dbt_run
        >> dbt_test
        >> train_hf_classifier
        >> run_investigation_agent
    )
