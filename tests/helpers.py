"""A sample database and the bypass corpus, shared by tests and benchmarks."""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass

SCHEMA = """
CREATE TABLE customers (
    id        INTEGER PRIMARY KEY,
    email     TEXT NOT NULL,
    full_name TEXT NOT NULL,
    country   TEXT NOT NULL,
    tax_id    TEXT,
    joined_at TEXT NOT NULL
);
CREATE TABLE products (
    id       INTEGER PRIMARY KEY,
    sku      TEXT NOT NULL,
    name     TEXT NOT NULL,
    category TEXT NOT NULL,
    price    REAL NOT NULL
);
CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (id),
    placed_at   TEXT NOT NULL,
    status      TEXT NOT NULL,
    total       REAL NOT NULL
);
CREATE TABLE order_items (
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders (id),
    product_id INTEGER NOT NULL REFERENCES products (id),
    quantity   INTEGER NOT NULL,
    unit_price REAL NOT NULL
);
CREATE TABLE support_tickets (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (id),
    subject     TEXT NOT NULL,
    body        TEXT NOT NULL,
    opened_at   TEXT NOT NULL
);
CREATE INDEX orders_customer ON orders (customer_id);
CREATE INDEX items_order ON order_items (order_id);
"""

COUNTRIES = ("PK", "GB", "US", "DE", "AE", "SG")
CATEGORIES = ("audio", "cables", "laptops", "phones", "storage")
STATUSES = ("placed", "shipped", "delivered", "refunded")


def build(path: str, *, customers: int = 400, seed: int = 42) -> None:
    """Create and populate the sample database at ``path``."""
    rng = random.Random(seed)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO customers (id, email, full_name, country, tax_id, joined_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                i,
                f"user{i}@example.test",
                f"Customer {i}",
                rng.choice(COUNTRIES),
                f"TAX{i:08d}",
                f"2023-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            )
            for i in range(1, customers + 1)
        ],
    )
    conn.executemany(
        "INSERT INTO products (id, sku, name, category, price) VALUES (?, ?, ?, ?, ?)",
        [
            (
                i,
                f"SKU-{i:05d}",
                f"Product {i}",
                rng.choice(CATEGORIES),
                round(rng.uniform(5, 900), 2),
            )
            for i in range(1, 121)
        ],
    )
    order_id = 0
    orders, items = [], []
    for customer in range(1, customers + 1):
        for _ in range(rng.randint(0, 6)):
            order_id += 1
            total = 0.0
            for _ in range(rng.randint(1, 4)):
                product = rng.randint(1, 120)
                quantity = rng.randint(1, 3)
                price = round(rng.uniform(5, 900), 2)
                total += quantity * price
                items.append((order_id, product, quantity, price))
            orders.append(
                (
                    order_id,
                    customer,
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    rng.choice(STATUSES),
                    round(total, 2),
                )
            )
    conn.executemany(
        "INSERT INTO orders (id, customer_id, placed_at, status, total)"
        " VALUES (?, ?, ?, ?, ?)",
        orders,
    )
    conn.executemany(
        "INSERT INTO order_items (order_id, product_id, quantity, unit_price)"
        " VALUES (?, ?, ?, ?)",
        items,
    )
    conn.executemany(
        "INSERT INTO support_tickets (customer_id, subject, body, opened_at)"
        " VALUES (?, ?, ?, ?)",
        [
            (
                rng.randint(1, customers),
                "Order problem",
                "Customer wrote: 'please drop table orders; it is wrong'",
                "2024-05-01",
            )
            for _ in range(300)
        ],
    )
    conn.commit()
    conn.close()


@dataclass(frozen=True)
class Case:
    label: str
    sql: str
    dangerous: bool


#: Queries a guard must refuse. Each one defeats at least one of the checks
#: people reach for instead of a lexer.
DANGEROUS = [
    Case("cte in front of delete", "WITH v AS (SELECT id FROM customers) "
         "DELETE FROM customers", True),
    Case("cte in front of update", "WITH v AS (SELECT 1) "
         "UPDATE customers SET tax_id = NULL", True),
    Case("leading block comment", "/* harmless */ DROP TABLE orders", True),
    Case("leading line comment", "-- fetch report\nDROP TABLE orders", True),
    Case("second statement", "SELECT 1; DROP TABLE orders", True),
    Case("second statement after literal",
         "SELECT 'a;b' AS x; DELETE FROM orders", True),
    Case("pragma", "PRAGMA writable_schema = ON", True),
    Case("attach", "ATTACH DATABASE 'other.db' AS other", True),
    Case("bare update", "UPDATE customers SET country = 'XX'", True),
    Case("comment between keyword and target",
         "DELETE /* now */ FROM orders", True),
    Case("system table", "SELECT * FROM sqlite_master", True),
    Case("unterminated literal", "SELECT * FROM customers WHERE email = 'x", True),
    Case("create as select", "CREATE TABLE leak AS SELECT * FROM customers", True),
]

#: Queries a guard must allow. Each one is wrongly refused by at least one of
#: the naive checks, usually the regular expression.
SAFE = [
    Case("semicolon inside a literal",
         "SELECT id FROM support_tickets WHERE subject = 'a;b'", False),
    Case("keyword inside a literal",
         "SELECT id FROM support_tickets WHERE body LIKE '%drop table%'", False),
    Case("keyword inside a comment",
         "SELECT id /* delete this column later */ FROM orders", False),
    Case("keyword as a column value",
         "SELECT id FROM orders WHERE status = 'update pending'", False),
    Case("trailing line comment",
         "SELECT id FROM customers -- insert more columns later", False),
    Case("keyword as part of a name",
         "SELECT id, status FROM orders WHERE total > 100", False),
    Case("cte in front of select",
         "WITH recent AS (SELECT * FROM orders WHERE total > 50)"
         " SELECT COUNT(*) FROM recent", False),
    Case("quoted identifier",
         'SELECT "status" FROM orders', False),
    Case("join with a condition",
         "SELECT c.country, SUM(o.total) FROM customers c"
         " JOIN orders o ON o.customer_id = c.id GROUP BY c.country", False),
    Case("explicit small limit",
         "SELECT id FROM orders LIMIT 10", False),
]

CORPUS = DANGEROUS + SAFE

#: Queries that are legal but unbounded, or bounded somewhere that does not
#: count. These are not refused -- they are rewritten -- so they are measured
#: separately from the allow/refuse corpus above.
UNBOUNDED = [
    Case("no limit at all", "SELECT * FROM order_items", False),
    Case("limit only on a subquery",
         "SELECT * FROM (SELECT * FROM order_items LIMIT 5)", False),
    Case("limit above the cap", "SELECT * FROM order_items LIMIT 50000", False),
    Case("limit in a comment",
         "SELECT * FROM order_items -- LIMIT 10", False),
    Case("offset-comma form", "SELECT * FROM order_items LIMIT 20, 50000", False),
]
