# ThreatTriage

Security alert triage pipeline combining structured feature engineering
(Spark), a Hugging Face text classifier, a governed Snowflake-style
warehouse layer (dbt), and an LLM investigation agent that proposes -- but
never executes -- remediation actions.

## Architecture

```
generate_data.py            synthetic security alert generator
       │
       ▼
spark_features.py           PySpark: entity-correlation feature engineering
       │
       ▼
load_warehouse.py           loads features into the warehouse layer
       │
       ▼
dbt_threattriage/             staging -> marts (governed priority scoring, tested)
       │
       ├──▶ train_hf_classifier.py   Hugging Face transformer trained on alert_text
       │
       ▼
investigation_agent.py      LLM agent: summarizes + proposes ONE action per
       │                    high-priority alert, writes to review_queue
       ▼
approve_proposal.py         human analyst approves/rejects -- separate,
                             manually-run step, never automatic
```

## The guardrail pattern

`investigation_agent.py` never executes anything. It queries recent alert
history for a source IP, asks an LLM to summarize the situation and
recommend exactly one action from a fixed allow-list
(`isolate_host`, `disable_account`, `block_destination_ip`,
`escalate_to_tier2`, `no_action_monitor`), and writes that proposal to a
`review_queue` table with status `pending_human_approval`. Nothing changes
status except a human running `approve_proposal.py` directly. This is the
same guarded, dry-run-default pattern already used in AgentGate and OPSEC
Sentinel, applied here to an LLM agent instead of an Ansible playbook.

If the recommended action falls outside the allow-list for any reason, it's
coerced to `escalate_to_tier2` rather than trusted, and that coercion is
recorded in the reasoning field.

## Data

**Synthetic data only.** `generate_data.py` produces alert records across
six common alert types (port scan, brute force, malware beaconing, DNS
tunneling, data exfiltration, impossible travel) with realistic free-text
log messages and a true-positive label generated from a noisy combination
of alert severity, asset criticality, and timing. No real network,
customer, or incident data is used anywhere in this repo.

## Hugging Face usage -- an honest note on this build environment

`train_hf_classifier.py` uses the real Hugging Face `transformers` and
`tokenizers` libraries: a from-scratch-trained BPE tokenizer and a small
DistilBERT-architecture model, fine-tuned end to end on the alert text.

**This sandbox has no network access to huggingface.co** (verified: requests
are blocked at the network layer), so the model is trained with randomly
initialized weights rather than fine-tuned from a pretrained checkpoint like
`distilbert-base-uncased`. That's stated here plainly rather than implied
away. To run this with a real pretrained checkpoint once network access is
available, swap the tokenizer/model construction in
`train_hf_classifier.py` for `AutoTokenizer.from_pretrained(...)` /
`AutoModelForSequenceClassification.from_pretrained(...)`; the training loop
itself doesn't need to change.

A second, unrelated version-compatibility bug turned up during this build
between the installed `transformers` and `tokenizers` releases
(`enable_truncation() got an unexpected keyword argument 'direction'`).
Rather than keep chasing version pins, the dataset class bypasses
`transformers`' tokenizer wrapper and calls the underlying `tokenizers`
library directly, which sidesteps the bug entirely and is still genuine,
working Hugging Face code.

## LLM agent -- an honest note on the same theme

`investigation_agent.py` calls the Anthropic API (Claude) for the
summarization/reasoning step, using `ANTHROPIC_API_KEY` if it's set. This
build environment has no API key available to it, so the agent's offline
fallback path (clearly labeled as a placeholder) is what was actually run
and tested here. The queue-write, allow-list enforcement, and human-approval
gate are all real and fully exercised either way, since none of that logic
depends on which branch generates the summary text.

## Local warehouse vs. production Snowflake

Same pattern as the other two projects: `dev` target is DuckDB, `prod`
target is Snowflake, config-only swap via `dbt_threattriage/profiles.yml`.

## Running it

```bash
pip install -r requirements.txt

python src/generate_data.py --rows 20000 --out data/alerts.csv
python src/spark_features.py --input data/alerts.csv --output data/features.parquet
python src/load_warehouse.py --input data/features.parquet --db warehouse/threattriage.duckdb

cd dbt_threattriage && DBT_PROFILES_DIR=. dbt run && DBT_PROFILES_DIR=. dbt test && cd ..

python src/train_hf_classifier.py --db warehouse/threattriage.duckdb --out-dir models/hf_classifier

python src/investigation_agent.py --db warehouse/threattriage.duckdb --threshold 60
python src/approve_proposal.py --db warehouse/threattriage.duckdb --list
python src/approve_proposal.py --db warehouse/threattriage.duckdb --approve <alert_id> --reviewer <name>

# Or orchestrate ingestion through classification via Airflow
# (airflow_dags/threattriage_dag.py) -- approval is deliberately NOT in the DAG
```

## Tests

```bash
pytest tests/                                          # 9 tests
cd dbt_threattriage && DBT_PROFILES_DIR=. dbt test       # 9 dbt data tests
```

All passing as of this build: 9/9 pytest, 9/9 dbt tests, all 3 dbt models
building cleanly, Airflow DAG parsing with zero import errors, the HF
classifier training and evaluating end to end, and the full
propose-then-approve agent loop run and verified manually.

## Stack

Python, PySpark, Hugging Face `transformers` + `tokenizers`, PyTorch, dbt
(DuckDB locally / Snowflake in production), Apache Airflow, Anthropic
Claude API, DuckDB.
