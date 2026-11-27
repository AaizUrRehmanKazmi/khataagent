"""Scheduler entry point. Run daily from cron, Celery beat or n8n (Execute Command).

  python scripts/run_reminders.py --mode dry_run     # preview, sends nothing
  python scripts/run_reminders.py --mode approval    # queue drafts for a human
  python scripts/run_reminders.py --mode send        # needs GMAIL_USER / GMAIL_APP_PASSWORD

Cron example (09:00 daily):  0 9 * * *  cd /app && python scripts/run_reminders.py --mode approval
"""
import argparse
import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import ledger, reminders  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.getenv("KHATA_DB", "khata.db"))
    ap.add_argument("--mode", choices=reminders.MODES, default="dry_run")
    ap.add_argument("--llm", action="store_true", help="let an LLM draft the wording (guardrailed)")
    a = ap.parse_args()
    con = ledger.connect(a.db)
    try:
        sender = reminders.SMTPSender() if a.mode == "send" else None
    except KeyError as e:
        sys.exit(f"send mode needs the {e.args[0]} environment variable "
                 "(Gmail address and an app password; see README)")
    out = reminders.run_reminders(con, date.today(), sender,
                                  reminders.llm_drafter if a.llm else None, a.mode)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
