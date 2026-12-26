from agent.db.database import get_connection

with get_connection() as conn:

    tables = ["customers", "orders", "payments", "returns"]

    for table in tables:
        result = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()

        print(f"{table}: {result[0]} records")

    print("\nOrders:")

    orders = conn.execute("""
        SELECT order_id, customer_id,
               total_amount_paise, status
        FROM orders
    """).fetchall()

    for order in orders:
        print(dict(order))