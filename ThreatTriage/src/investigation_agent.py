"""
investigation_agent.py

For alerts above a priority threshold, this agent:
  1. Queries the warehouse for the source IP's recent alert history
     (entity correlation the analyst would otherwise pull manually)
  2. Builds a structured investigation summary using an LLM
  3. Proposes ONE remediation action from an allow-listed set
  4. Writes the proposal to a review queue for human approval -- it never
     executes an action itself

This follows the same guarded, human-in-the-loop pattern already used in
AgentGate and OPSEC Sentinel: the agent recommends, a human approves, and
the approval step is a separate, auditable call.

Uses the Anthropic API (Claude) for the summarization/reasoning step, since
that's the LLM this project's other agent-pattern work (AgentGate, OPSEC
Sentinel) already uses, and Anthropic's API is reachable from this
environment (unlike huggingface.co). Requires ANTHROPIC_API_KEY to be set;
without it, the agent runs in a documented offline mode that fills the
summary with a placeholder so the rest of the pipeline (queue write,
approval gate) can still be exercised and tested.

Usage:
    python src/investigation_agent.py --db warehouse/threattriage.duckdb --threshold 60
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import duckdb

ALLOWED_ACTIONS = [
    "isolate_host",
    "disable_account",
    "block_destination_ip",
    "escalate_to_tier2",
    "no_action_monitor",
]

SYSTEM_PROMPT = """You are a SOC (Security Operations Center) triage assistant. \
You are given a high-priority security alert plus the recent alert history \
for the same source IP. Produce a concise investigation summary and \
recommend exactly ONE action from this fixed list: isolate_host, \
disable_account, block_destination_ip, escalate_to_tier2, no_action_monitor.

You do not have the authority to take any action yourself. A human analyst \
reviews and approves every recommendation before anything happens. Respond \
ONLY as JSON with keys: summary (string, 2-4 sentences), recommended_action \
(one of the allowed values), confidence (low/medium/high), \
reasoning (string, 1-2 sentences on why this action and not a more or less \
aggressive one)."""


def get_recent_history(con, src_ip: str, step_minute: int, lookback_minutes: int = 120):
    return con.execute(
        """
        SELECT alert_id, alert_type, alert_text, priority_score, step_minute
        FROM fct_alerts
        WHERE src_ip = ?
          AND step_minute BETWEEN ? AND ?
        ORDER BY step_minute
        """,
        [src_ip, step_minute - lookback_minutes, step_minute],
    ).fetchdf()


def build_user_prompt(alert_row, history_df) -> str:
    history_lines = "\n".join(
        f"- [{r.step_minute}min] {r.alert_type} (priority {r.priority_score}): {r.alert_text}"
        for r in history_df.itertuples()
    )
    return f"""ALERT UNDER REVIEW:
Type: {alert_row['alert_type']}
Source IP: {alert_row['src_ip']}
Destination IP: {alert_row['dst_ip']}
Asset criticality: {alert_row['asset_criticality']}
Priority score: {alert_row['priority_score']}
Message: {alert_row['alert_text']}

RECENT ALERT HISTORY FOR THIS SOURCE IP (last 120 minutes):
{history_lines if len(history_df) else '(no other alerts in this window)'}
"""


def call_claude(system_prompt: str, user_prompt: str) -> dict:
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("anthropic package not installed; run `pip install anthropic`.")

    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text = "".join(block.text for block in response.content if hasattr(block, "text"))
    return json.loads(text)


def offline_fallback(alert_row) -> dict:
    """
    Used when ANTHROPIC_API_KEY is not set, so the rest of the pipeline
    (queue write, approval gate, tests) can still be exercised without a
    live API call. Clearly marked as a placeholder, not a real assessment.
    """
    return {
        "summary": "[OFFLINE MODE - no ANTHROPIC_API_KEY set. This is a placeholder, not a real assessment.]",
        "recommended_action": "escalate_to_tier2",
        "confidence": "low",
        "reasoning": "Offline fallback always escalates rather than guessing at a more specific action.",
    }


def investigate(con, alert_row) -> dict:
    history = get_recent_history(con, alert_row["src_ip"], int(alert_row["step_minute"]))

    if os.environ.get("ANTHROPIC_API_KEY"):
        user_prompt = build_user_prompt(alert_row, history)
        result = call_claude(SYSTEM_PROMPT, user_prompt)
    else:
        result = offline_fallback(alert_row)

    if result.get("recommended_action") not in ALLOWED_ACTIONS:
        result["recommended_action"] = "escalate_to_tier2"
        result["reasoning"] = (result.get("reasoning", "") + " [action coerced: model returned a value outside the allowed set]").strip()

    result["alert_id"] = alert_row["alert_id"]
    result["src_ip"] = alert_row["src_ip"]
    result["related_alert_count"] = int(len(history))
    result["status"] = "pending_human_approval"
    result["generated_at"] = datetime.now(timezone.utc).isoformat()
    return result


def write_to_review_queue(con, proposals):
    con.execute("""
        CREATE TABLE IF NOT EXISTS review_queue (
            alert_id VARCHAR,
            src_ip VARCHAR,
            summary VARCHAR,
            recommended_action VARCHAR,
            confidence VARCHAR,
            reasoning VARCHAR,
            related_alert_count INTEGER,
            status VARCHAR,
            generated_at VARCHAR
        )
    """)
    for p in proposals:
        con.execute(
            """
            INSERT INTO review_queue
            (alert_id, src_ip, summary, recommended_action, confidence,
             reasoning, related_alert_count, status, generated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                p["alert_id"], p["src_ip"], p["summary"], p["recommended_action"],
                p["confidence"], p["reasoning"], p["related_alert_count"],
                p["status"], p["generated_at"],
            ],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, default="warehouse/threattriage.duckdb")
    parser.add_argument("--threshold", type=float, default=60.0)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    con = duckdb.connect(args.db)
    high_priority = con.execute(
        """
        SELECT alert_id, alert_type, src_ip, dst_ip, asset_criticality,
               priority_score, alert_text, step_minute
        FROM fct_alerts
        WHERE priority_score >= ?
        ORDER BY priority_score DESC
        LIMIT ?
        """,
        [args.threshold, args.limit],
    ).fetchdf()

    print(f"Found {len(high_priority)} alerts at or above priority {args.threshold}.")
    if os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is set: generating live investigation summaries.")
    else:
        print("ANTHROPIC_API_KEY not set: running in offline fallback mode (see --help).")

    proposals = [investigate(con, row) for _, row in high_priority.iterrows()]
    write_to_review_queue(con, proposals)

    print(f"\nWrote {len(proposals)} proposals to review_queue. All pending_human_approval.")
    for p in proposals[:5]:
        print(f"  [{p['alert_id']}] {p['recommended_action']} (confidence: {p['confidence']}) - {p['summary'][:80]}")

    con.close()


if __name__ == "__main__":
    main()
