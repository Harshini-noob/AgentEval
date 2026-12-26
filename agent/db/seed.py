
from agent.db.database import get_connection, initialize_database


def seed_database():
    initialize_database()

    with get_connection() as conn:

        # Customers
        conn.executemany("""
            INSERT OR IGNORE INTO customers
            (customer_id, name, email)
            VALUES (?, ?, ?)
        """, [
            ("CUST001", "Aarav", "aarav@example.com"),
            ("CUST002", "Diya", "diya@example.com"),
            ("CUST003", "Rahul", "rahul@example.com"),
            ("CUST004", "Meera", "meera@example.com"),
            ("CUST005", "Arjun", "arjun@example.com"),
        ])

        # Orders
        conn.executemany("""
            INSERT OR IGNORE INTO orders
            (order_id, customer_id, total_amount_paise,
             status, delivered_at)
            VALUES (?, ?, ?, ?, ?)
        """, [
            ("ORD1001", "CUST001", 500000, "delivered", "2026-12-10"),
            ("ORD1002", "CUST001", 250000, "delivered", "2026-11-01"),
            ("ORD1003", "CUST002", 750000, "shipped", None),
            ("ORD1004", "CUST003", 300000, "delivered", "2026-12-20"),
            ("ORD1005", "CUST004", 120000, "cancelled", None),
            ("ORD1006", "CUST005", 900000, "delivered", "2026-12-05"),
        ])

        # Payments
        conn.executemany("""
            INSERT OR IGNORE INTO payments
            (payment_id, order_id, amount_paise,
             refunded_amount_paise)
            VALUES (?, ?, ?, ?)
        """, [
            ("PAY001", "ORD1001", 500000, 0),
            ("PAY002", "ORD1002", 250000, 0),
            ("PAY003", "ORD1003", 750000, 0),
            ("PAY004", "ORD1004", 300000, 0),
            ("PAY005", "ORD1005", 120000, 120000),
            ("PAY006", "ORD1006", 900000, 0),
        ])

        # Existing return records
        conn.executemany("""
            INSERT OR IGNORE INTO returns
            (return_id, order_id, reason, status, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, [
            ("RET001", "ORD1002", "Damaged item", "rejected", "2026-11-05"),
        ])

    print("Synthetic seed data inserted successfully.")


if __name__ == "__main__":
    seed_database()
