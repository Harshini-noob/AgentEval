
import sqlite3
from pathlib import Path

# Store database in the project root
BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "agent_eval.db"


def get_connection():
    """Create a SQLite database connection."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    """Create all required database tables."""

    with get_connection() as conn:

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            total_amount_paise INTEGER NOT NULL
                CHECK(total_amount_paise >= 0),
            status TEXT NOT NULL
                CHECK(status IN (
                    'placed', 'processing', 'shipped',
                    'delivered', 'cancelled'
                )),
            delivered_at TEXT,
            FOREIGN KEY(customer_id)
                REFERENCES customers(customer_id)
        );

        CREATE TABLE IF NOT EXISTS payments (
            payment_id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL UNIQUE,
            amount_paise INTEGER NOT NULL
                CHECK(amount_paise >= 0),
            refunded_amount_paise INTEGER NOT NULL DEFAULT 0
                CHECK(refunded_amount_paise >= 0),
            CHECK(refunded_amount_paise <= amount_paise),
            FOREIGN KEY(order_id)
                REFERENCES orders(order_id)
        );

        CREATE TABLE IF NOT EXISTS returns (
            return_id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL
                CHECK(status IN (
                    'requested', 'approved',
                    'rejected', 'completed'
                )),
            created_at TEXT NOT NULL,
            FOREIGN KEY(order_id)
                REFERENCES orders(order_id)
        );
        """)

    print(f"Database initialized: {DB_PATH}")


if __name__ == "__main__":
    initialize_database()
