"""Seed demo data: workspace 'demo-corp', admin + viewer accounts, and a sample policy document.

Usage:  python seed.py
Safe to re-run: existing users/documents are left untouched.
"""
import os
import tempfile

from werkzeug.security import generate_password_hash

import config
import db
import rag

WORKSPACE = "demo-corp"
POLICY_FILENAME = "company_policy.md"

SAMPLE_POLICY = """# Northwind Technologies Employee Policy Handbook

## 1. Working Hours
Standard working hours are 40 hours per week. Core collaboration hours are 10:00 to 16:00 IST.
Employees may start their day anywhere between 8:00 and 11:00 as long as core hours are covered.

## 2. Leave Policy
Every full-time employee receives 24 days of paid annual leave per calendar year.
Employees also receive 12 days of paid sick leave per year.
Up to 10 unused annual leave days can be carried forward into the next year.
Leave longer than 3 days must be requested at least 5 working days in advance through the HR portal.
Maternity leave is 26 weeks and paternity leave is 10 days.

## 3. Remote Work
After completing the 6-month probation period, employees may work remotely up to 3 days per week with manager approval.
A VPN connection is mandatory when accessing company systems from home.
Employees receive a one-time home office allowance of Rs 15,000.

## 4. Travel and Expense Reimbursement
Expense claims must be submitted within 30 days of the expense date through the finance portal.
Receipts are required for any single expense above Rs 500.
Meals during business travel are reimbursed up to Rs 1,500 per day, and flights must be booked in economy class.
Approved claims are reimbursed within 15 business days.

## 5. Information Security
Passwords must be at least 14 characters long and multi-factor authentication is mandatory for all company accounts.
A lost or stolen laptop must be reported to the security team within 2 hours of discovery.
Customer data must never be stored on personal devices, and USB storage devices are blocked on company laptops.

## 6. Learning and Development
Each employee has an annual learning budget of Rs 40,000 for courses, books and certifications.
Employees also get 5 paid learning days per year to attend training or conferences.

## 7. Performance Reviews
Performance reviews are held twice a year, in April and October.
Each review combines a self-assessment, manager feedback and goal setting for the next six months.

## 8. Notice Period and Probation
The probation period for new hires is 6 months, during which the notice period is one month.
After confirmation, the notice period for resignation is 60 days.
"""


def main():
    conn = db.connect()
    db.init_db(conn)

    ws = db.query_one(conn, "SELECT id FROM workspaces WHERE name = ?", (WORKSPACE,))
    ws_id = ws["id"] if ws else db.execute(conn, "INSERT INTO workspaces (name) VALUES (?)", (WORKSPACE,))

    accounts = [("admin", config.SEED_ADMIN_PASSWORD, "admin"), ("viewer", config.SEED_VIEWER_PASSWORD, "viewer")]
    admin_id = None
    for username, password, role in accounts:
        row = db.query_one(conn, "SELECT id FROM users WHERE username = ?", (username,))
        if row is None:
            uid = db.execute(
                conn,
                "INSERT INTO users (workspace_id, username, password_hash, role) VALUES (?, ?, ?, ?)",
                (ws_id, username, generate_password_hash(password), role),
            )
            print(f"Created {role}: {username}")
        else:
            uid = row["id"]
            print(f"Exists: {username}")
        if role == "admin":
            admin_id = uid

    os.makedirs("sample_docs", exist_ok=True)
    with open(os.path.join("sample_docs", POLICY_FILENAME), "w", encoding="utf-8") as handle:
        handle.write(SAMPLE_POLICY)

    existing = db.query_one(
        conn, "SELECT id FROM documents WHERE workspace_id = ? AND filename = ?", (ws_id, POLICY_FILENAME)
    )
    if existing is None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "policy.md")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(SAMPLE_POLICY)
            doc_id = db.execute(
                conn,
                "INSERT INTO documents (workspace_id, filename, file_size, status, uploaded_by) "
                "VALUES (?, ?, ?, 'processing', ?)",
                (ws_id, POLICY_FILENAME, len(SAMPLE_POLICY.encode("utf-8")), admin_id),
            )
            chunks = rag.ingest_document(conn, doc_id, ws_id, path, "md")
        print(f"Ingested {POLICY_FILENAME}: {chunks} chunks")
    else:
        print(f"Exists: {POLICY_FILENAME}")

    print(f"\nWorkspace: {WORKSPACE}")
    print(f"  admin  / {config.SEED_ADMIN_PASSWORD}")
    print(f"  viewer / {config.SEED_VIEWER_PASSWORD}")
    conn.close()


if __name__ == "__main__":
    main()
