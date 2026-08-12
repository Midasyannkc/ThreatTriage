"""
approve_proposal.py

The human half of the investigation agent's guarded pattern: lists pending
proposals and lets an analyst approve or reject each one. Nothing in
investigation_agent.py ever calls this automatically -- a human has to run
it, which is the point.

Usage:
    python src/approve_proposal.py --db warehouse/threattriage.duckdb --list
    python src/approve_proposal.py --db warehouse/threattriage.duckdb --approve A00010128 --reviewer jdoe
    python src/approve_proposal.py --db warehouse/threattriage.duckdb --reject A00010128 --reviewer jdoe --reason "false positive, known scanner"
"""
import argparse
from datetime import datetime, timezone
import duckdb


def list_pending(con):
    rows = con.execute(
        "SELECT alert_id, src_ip, recommended_action, confidence, status FROM review_queue "
        "WHERE status = 'pending_human_approval' ORDER BY generated_at"
    ).fetchdf()
    if rows.empty:
        print("No pending proposals.")
        return
    for r in rows.itertuples():
        print(f"[{r.alert_id}] src_ip={r.src_ip} action={r.recommended_action} confidence={r.confidence}")


def set_decision(con, alert_id, decision, reviewer, reason=None):
    con.execute("""
        ALTER TABLE review_queue ADD COLUMN IF NOT EXISTS reviewer VARCHAR
    """)
    con.execute("""
        ALTER TABLE review_queue ADD COLUMN IF NOT EXISTS decision_reason VARCHAR
    """)
    con.execute("""
        ALTER TABLE review_queue ADD COLUMN IF NOT EXISTS decided_at VARCHAR
    """)
    con.execute(
        """
        UPDATE review_queue
        SET status = ?, reviewer = ?, decision_reason = ?, decided_at = ?
        WHERE alert_id = ?
        """,
        [decision, reviewer, reason, datetime.now(timezone.utc).isoformat(), alert_id],
    )
    print(f"Alert {alert_id} marked {decision} by {reviewer}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, default="warehouse/threattriage.duckdb")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--approve", type=str, help="alert_id to approve")
    parser.add_argument("--reject", type=str, help="alert_id to reject")
    parser.add_argument("--reviewer", type=str)
    parser.add_argument("--reason", type=str, default=None)
    args = parser.parse_args()

    con = duckdb.connect(args.db)

    if args.list:
        list_pending(con)
    elif args.approve:
        if not args.reviewer:
            raise SystemExit("--reviewer is required to approve a proposal.")
        set_decision(con, args.approve, "approved", args.reviewer, args.reason)
    elif args.reject:
        if not args.reviewer:
            raise SystemExit("--reviewer is required to reject a proposal.")
        set_decision(con, args.reject, "rejected", args.reviewer, args.reason)
    else:
        parser.print_help()

    con.close()


if __name__ == "__main__":
    main()
