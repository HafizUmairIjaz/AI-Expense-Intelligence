
import sqlite3
import csv
import json
import uuid

from pathlib import Path
from datetime import datetime


# =====================================================
# DATABASE CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_DIR = BASE_DIR / "database"
DATABASE_DIR.mkdir(exist_ok=True)

DB_PATH = DATABASE_DIR / "expense_intelligence.db"

OLD_EXPENSES_PATH = BASE_DIR / "dataset" / "user_expenses.csv"
OLD_BUDGET_PATH = BASE_DIR / "dataset" / "budgets.json"


# =====================================================
# DATABASE CONNECTION
# =====================================================

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# =====================================================
# CREATE DATABASE TABLES
# =====================================================

def create_tables():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id TEXT PRIMARY KEY,
                date TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL CHECK(amount >= 0),
                anomaly_status TEXT DEFAULT 'Not Checked'
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS budgets (
                month TEXT PRIMARY KEY,
                total REAL NOT NULL DEFAULT 0
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS category_budgets (
                month TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL DEFAULT 0,

                PRIMARY KEY (month, category),

                FOREIGN KEY (month)
                REFERENCES budgets(month)
                ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_expenses_date
            ON expenses(date)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_expenses_category
            ON expenses(category)
        """)


# =====================================================
# MIGRATE OLD CSV EXPENSES
# =====================================================

def migrate_expenses():

    if not OLD_EXPENSES_PATH.exists():
        print("No old expense CSV found. Skipping expense migration.")
        return

    inserted = 0

    with get_connection() as conn:

        with open(
            OLD_EXPENSES_PATH,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                expense_id = (
                    row.get("id") or str(uuid.uuid4())
                ).strip()

                expense_date = str(row.get("date", "")).strip()

                if not expense_date:
                    continue

                # Normalize date where possible
                try:
                    expense_date = datetime.fromisoformat(
                        expense_date
                    ).strftime("%Y-%m-%d")
                except ValueError:
                    expense_date = expense_date[:10]

                description = str(
                    row.get("description", "")
                ).strip()

                category = str(
                    row.get("category", "Miscellaneous")
                ).strip()

                try:
                    amount = float(row.get("amount", 0))
                except (ValueError, TypeError):
                    continue

                anomaly_status = str(
                    row.get("anomaly_status", "Not Checked")
                ).strip()

                if not description or amount < 0:
                    continue

                cursor = conn.execute("""
                    INSERT OR IGNORE INTO expenses (
                        id, date, description, category,
                        amount, anomaly_status
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    expense_id,
                    expense_date,
                    description,
                    category or "Miscellaneous",
                    amount,
                    anomaly_status or "Not Checked"
                ))

                inserted += cursor.rowcount

    print(f"Expense migration completed. New records: {inserted}")


# =====================================================
# MIGRATE OLD JSON BUDGETS
# =====================================================

def migrate_budgets():

    if not OLD_BUDGET_PATH.exists():
        print("No old budget JSON found. Skipping budget migration.")
        return

    try:

        with open(
            OLD_BUDGET_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            old_budgets = json.load(file)

    except (json.JSONDecodeError, OSError):
        print("Could not read old budgets.json.")
        return

    migrated = 0

    with get_connection() as conn:

        for month, budget_data in old_budgets.items():

            # Support old format where budget may be a number
            if isinstance(budget_data, (int, float)):
                total = float(budget_data)
                categories = {}

            else:
                total = float(budget_data.get("total", 0))
                categories = budget_data.get("categories", {})

            conn.execute("""
                INSERT OR IGNORE INTO budgets (month, total)
                VALUES (?, ?)
            """, (month, total))

            for category, amount in categories.items():

                conn.execute("""
                    INSERT OR IGNORE INTO category_budgets (
                        month, category, amount
                    )
                    VALUES (?, ?, ?)
                """, (
                    month,
                    category,
                    float(amount)
                ))

            migrated += 1

    print(f"Budget migration completed. Months checked: {migrated}")


# =====================================================
# INITIALIZE DATABASE
# =====================================================

def init_db():

    create_tables()
    migrate_expenses()
    migrate_budgets()

    print("\nDatabase initialized successfully!")
    print(f"Database location: {DB_PATH}")


# =====================================================
# EXPENSE CRUD OPERATIONS
# =====================================================

def add_expense(
    expense_date,
    description,
    category,
    amount,
    anomaly_status="Not Checked"
):

    expense_id = str(uuid.uuid4())

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO expenses (
                id, date, description, category,
                amount, anomaly_status
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            expense_id,
            str(expense_date),
            description,
            category,
            float(amount),
            anomaly_status
        ))

    return expense_id


def get_all_expenses():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT *
            FROM expenses
            ORDER BY date DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_expense(expense_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT *
            FROM expenses
            WHERE id = ?
        """, (expense_id,)).fetchone()

    return dict(row) if row else None


def update_expense(
    expense_id,
    expense_date,
    description,
    category,
    amount,
    anomaly_status="Not Checked"
):

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE expenses
            SET date = ?,
                description = ?,
                category = ?,
                amount = ?,
                anomaly_status = ?
            WHERE id = ?
        """, (
            str(expense_date),
            description,
            category,
            float(amount),
            anomaly_status,
            expense_id
        ))

    return cursor.rowcount > 0


def delete_expense(expense_id):

    with get_connection() as conn:

        cursor = conn.execute("""
            DELETE FROM expenses
            WHERE id = ?
        """, (expense_id,))

    return cursor.rowcount > 0


# =====================================================
# BUDGET OPERATIONS
# =====================================================

def save_monthly_budget(month, total):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO budgets (month, total)
            VALUES (?, ?)

            ON CONFLICT(month)
            DO UPDATE SET total = excluded.total
        """, (month, float(total)))


def get_monthly_budget(month):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT total
            FROM budgets
            WHERE month = ?
        """, (month,)).fetchone()

    return float(row["total"]) if row else 0.0


def save_category_budget(month, category, amount):

    # Ensure parent monthly budget exists
    with get_connection() as conn:

        conn.execute("""
            INSERT OR IGNORE INTO budgets (month, total)
            VALUES (?, 0)
        """, (month,))

        conn.execute("""
            INSERT INTO category_budgets (
                month, category, amount
            )
            VALUES (?, ?, ?)

            ON CONFLICT(month, category)
            DO UPDATE SET amount = excluded.amount
        """, (
            month,
            category,
            float(amount)
        ))


def get_category_budgets(month):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT category, amount
            FROM category_budgets
            WHERE month = ?
        """, (month,)).fetchall()

    return {
        row["category"]: float(row["amount"])
        for row in rows
    }


def get_all_budgets():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT month, total
            FROM budgets
            ORDER BY month DESC
        """).fetchall()

    return [dict(row) for row in rows]


# =====================================================
# MONTH OPERATIONS
# =====================================================

def delete_month(month):

    with get_connection() as conn:

        conn.execute(
            "DELETE FROM expenses WHERE substr(date, 1, 7) = ?",
            (month,)
        )

        conn.execute(
            "DELETE FROM budgets WHERE month = ?",
            (month,)
        )


# =====================================================
# DATABASE STATISTICS
# =====================================================

def get_database_stats():

    with get_connection() as conn:

        expense_count = conn.execute("""
            SELECT COUNT(*) FROM expenses
        """).fetchone()[0]

        budget_count = conn.execute("""
            SELECT COUNT(*) FROM budgets
        """).fetchone()[0]

        total_expenses = conn.execute("""
            SELECT COALESCE(SUM(amount), 0)
            FROM expenses
        """).fetchone()[0]

    return {
        "total_transactions": expense_count,
        "total_budget_months": budget_count,
        "total_expenses": float(total_expenses)
    }


# =====================================================
# RUN DIRECTLY
# =====================================================

if __name__ == "__main__":
    init_db()
