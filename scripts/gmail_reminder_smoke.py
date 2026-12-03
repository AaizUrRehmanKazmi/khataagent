"""Exercise the reminder approval workflow with a synthetic invoice and a self-send."""

import argparse
import os
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from app import ledger, reminders
from app.schemas import ExtractedInvoice, Party


INVOICE_NO = "KHATA-GMAIL-SMOKE-001"
TOTAL = Decimal("1500.00")
PAID = Decimal("250.00")
OUTSTANDING = TOTAL - PAID
GMAIL_CLIENT_FILE = Path(".env.gmail-client.json")


def gmail_settings() -> tuple[str, str]:
    settings = {}
    env_file = Path(".env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() in {"GMAIL_USER", "GMAIL_APP_PASSWORD"}:
                settings[key.strip()] = value.strip().strip("\"'")
    user = os.environ.get("GMAIL_USER", settings.get("GMAIL_USER", "")).strip()
    password = os.environ.get("GMAIL_APP_PASSWORD", settings.get("GMAIL_APP_PASSWORD", ""))
    return user, "".join(password.split())


def authorize_api(token_file: Path) -> None:
    from google_auth_oauthlib.flow import InstalledAppFlow

    if token_file.exists():
        raise SystemExit("An OAuth token already exists at the selected path.")
    if not GMAIL_CLIENT_FILE.is_file():
        raise SystemExit(f"Save the Google desktop OAuth client JSON as {GMAIL_CLIENT_FILE} first.")
    flow = InstalledAppFlow.from_client_secrets_file(str(GMAIL_CLIENT_FILE), [reminders.GMAIL_SEND_SCOPE])
    credentials = flow.run_local_server(port=0, timeout_seconds=180, prompt="consent")
    with token_file.open("x", encoding="utf-8") as token:
        token.write(credentials.to_json())
    print("Saved Gmail API authorization locally.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--send", action="store_true", help="enable approval and one live Gmail self-send")
    action.add_argument("--authorize-api", action="store_true", help="authorize a local Gmail API token")
    parser.add_argument("--transport", choices=("api", "smtp"), default="smtp")
    args = parser.parse_args()

    token_file = Path(os.getenv("GMAIL_TOKEN_FILE", reminders.GMAIL_TOKEN_FILE))
    if args.authorize_api:
        authorize_api(token_file)
        return

    user, password = gmail_settings() if args.send else ("reminder-smoke@example.invalid", "")
    if args.send and not user:
        raise SystemExit("Set GMAIL_USER locally before enabling a live send.")
    if args.send and args.transport == "api" and not token_file.is_file():
        raise SystemExit("Authorize Gmail API delivery first with --authorize-api.")
    if args.send and args.transport == "smtp" and not password:
        raise SystemExit("Set GMAIL_APP_PASSWORD locally before enabling an SMTP send.")

    live_db = Path(f"gmail-reminder-smoke-{args.transport}.sqlite3")
    if args.send:
        try:
            live_db.touch(exist_ok=False)
        except FileExistsError:
            raise SystemExit(f"An earlier live attempt is recorded in {live_db}. Check its history before retrying.") from None

    today = date.today()
    with closing(ledger.connect(str(live_db) if args.send else ":memory:")) as con:
        invoice_no = f"{INVOICE_NO}-{args.transport.upper()}" if args.send else INVOICE_NO
        invoice_id = ledger.add_invoice(con, ExtractedInvoice(
            supplier=Party(name="KhataAgent Test Shop"), customer=Party(name="KhataAgent Test Customer"),
            invoice_no=invoice_no, issue_date=today - timedelta(days=30), due_date=today - timedelta(days=3),
            line_items=[], subtotal=TOTAL, tax=Decimal("0.00"), total=TOTAL, currency="PKR",
        ))
        con.execute("UPDATE customers SET email = ?", (user,))
        ledger.record_payment(con, invoice_id, PAID, today)

        previews = reminders.run_reminders(con, today, mode="dry_run")
        if len(previews) != 1 or previews[0]["status"] != "dry_run" or con.execute(
                "SELECT COUNT(*) FROM reminders").fetchone()[0] != 0:
            raise SystemExit("Expected one dry-run preview and no stored reminder.")
        print("Dry-run preview passed. No reminder was stored or sent.")

        drafts = reminders.run_reminders(con, today, mode="approval")
        if len(drafts) != 1:
            raise SystemExit("Expected one approval draft. No email was sent.")
        draft = drafts[0]
        pending = con.execute("SELECT * FROM reminders WHERE invoice_id = ?", (invoice_id,)).fetchone()
        if (draft["status"] != "pending_approval" or draft["to"] != user
                or draft["invoice_no"] != invoice_no or Decimal(draft["outstanding"]) != OUTSTANDING
                or invoice_no not in draft["body"] or "PKR 1,250.00" not in draft["body"]
                or pending is None or pending["status"] != "pending_approval"
                or pending["to_addr"] != user or pending["message"] != draft["body"]
                or pending["subject"] != draft["subject"]):
            raise SystemExit("The queued draft did not match the expected recipient, invoice, or balance.")

        print(f"{draft['status']} | {invoice_no} | PKR {OUTSTANDING:,.2f}")
        print(f"Recipient: {'configured Gmail sender inbox' if args.send else user}")
        print(draft["body"])
        if not args.send or input("Type SEND to approve the Gmail self-send: ").strip() != "SEND":
            return

        sender = (reminders.GmailAPISender(user, token_file) if args.transport == "api"
                  else reminders.SMTPSender(user, password))
        result = reminders.approve_reminder(con, pending["id"], sender, today)
        history = con.execute("SELECT status FROM reminders WHERE id = ?", (pending["id"],)).fetchone()
        print(f"Approval result: {result['status']} | Reminder history: {history['status']}")
        if result["status"] != "sent" or history["status"] != "sent":
            raise SystemExit("Gmail send failed. Check the transport configuration and the inbox before retrying.")
        print(f"Confirm inbox receipt by searching for '{draft['subject']}'.")


if __name__ == "__main__":
    main()
