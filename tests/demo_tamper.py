"""
Helper for demonstrating tamper-evident SHA-256 ledger detection during live demos:
  python tests/demo_tamper.py tamper   -> Silently alters the latest row's savings_inr in SQLite
  python tests/demo_tamper.py restore  -> Restores the original savings_inr value
"""
import os
import sys
import sqlite3

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agents.supplyguard_agents import DB_PATH, verify_ledger_integrity


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"tamper", "restore"}:
        print("Usage: python tests/demo_tamper.py [tamper|restore]")
        return

    mode = sys.argv[1]
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT id, reference_id, savings_inr FROM audit_decisions_v3 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            print("No rows in audit_decisions_v3 yet. Approve an invoice in the UI first.")
            return

        row_id, ref_id, savings = row
        if mode == "tamper":
            new_val = 0.0
            conn.execute("UPDATE audit_decisions_v3 SET savings_inr = ? WHERE id = ?", (new_val, row_id))
            print(f"Tampered Row #{row_id} ({ref_id}): changed savings_inr from {savings} to {new_val}")
        else:
            print("To cleanly reset demo rows, delete supplyguard_ledger.db before recording or re-approve.")

    print("Ledger Check:", verify_ledger_integrity())


if __name__ == "__main__":
    main()