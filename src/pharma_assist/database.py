"""The analytics database: schema, reproducible demo data and safe read-only queries."""

import random
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE products (
    product_id        INTEGER PRIMARY KEY,
    name              TEXT NOT NULL UNIQUE,
    therapeutic_area  TEXT NOT NULL,
    list_price_usd    REAL NOT NULL CHECK (list_price_usd > 0)
);
CREATE TABLE territories (
    territory_id  INTEGER PRIMARY KEY,
    name          TEXT NOT NULL UNIQUE,
    region        TEXT NOT NULL
);
CREATE TABLE prescribers (
    prescriber_id  INTEGER PRIMARY KEY,
    territory_id   INTEGER NOT NULL REFERENCES territories(territory_id),
    specialty      TEXT NOT NULL,
    tier           TEXT NOT NULL CHECK (tier IN ('A', 'B', 'C'))
);
CREATE TABLE monthly_sales (
    product_id     INTEGER NOT NULL REFERENCES products(product_id),
    prescriber_id  INTEGER NOT NULL REFERENCES prescribers(prescriber_id),
    month          TEXT NOT NULL CHECK (month GLOB '20[0-9][0-9]-[01][0-9]'),
    units          INTEGER NOT NULL CHECK (units >= 0),
    net_sales_usd  REAL NOT NULL CHECK (net_sales_usd >= 0),
    PRIMARY KEY (product_id, prescriber_id, month)
) WITHOUT ROWID;
-- The primary key serves product lookups; these two serve time and territory questions.
CREATE INDEX idx_sales_month ON monthly_sales(month, product_id);
CREATE INDEX idx_prescribers_territory ON prescribers(territory_id);
"""

SCHEMA_SUMMARY = """\
products(product_id, name, therapeutic_area, list_price_usd)
territories(territory_id, name, region)  -- region: North, South, East, West
prescribers(prescriber_id, territory_id, specialty, tier)  -- tier: A, B, C
monthly_sales(product_id, prescriber_id, month, units, net_sales_usd)
  -- month is text 'YYYY-MM', from 2025-01 to 2026-06; one row per product, prescriber and month
Joins: monthly_sales.product_id = products.product_id;
monthly_sales.prescriber_id = prescribers.prescriber_id;
prescribers.territory_id = territories.territory_id"""

# name, therapeutic area, list price, prescribing specialty, monthly growth
PRODUCTS = [
    ("Velortin", "Diabetes", 850.0, "Endocrinology", 0.030),
    ("Corvantel", "Cardiology", 210.0, "Cardiology", -0.010),
    ("Respilane", "Respiratory", 2900.0, "Pulmonology", 0.020),
    ("Dermovair", "Dermatology", 3400.0, "Dermatology", 0.045),
    ("Cefavane", "Neurology", 620.0, "Neurology", 0.005),
]
TERRITORIES = [
    ("Boston", "North"), ("Chicago", "North"), ("Atlanta", "South"), ("Dallas", "South"),
    ("New York", "East"), ("Philadelphia", "East"), ("Seattle", "West"), ("Los Angeles", "West"),
]  # fmt: skip
MONTHS = [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 7)]
TIER_UNITS = {"A": 40, "B": 18, "C": 7}


def create_database(path: Path, seed: int = 7) -> None:
    """Build the demo database. The same seed always gives the same numbers."""
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?)",
            [(i, p[0], p[1], p[2]) for i, p in enumerate(PRODUCTS, 1)],
        )
        conn.executemany(
            "INSERT INTO territories VALUES (?, ?, ?)",
            [(i, *t) for i, t in enumerate(TERRITORIES, 1)],
        )
        prescribers, sales = [], []
        for territory_id in range(1, len(TERRITORIES) + 1):
            for product_id, (_, _, price, specialty, growth) in enumerate(PRODUCTS, 1):
                for _ in range(6):
                    prescriber_id = len(prescribers) + 1
                    tier = rng.choices("ABC", weights=[2, 3, 5])[0]
                    prescribers.append((prescriber_id, territory_id, specialty, tier))
                    for index, month in enumerate(MONTHS):
                        expected = TIER_UNITS[tier] * (1 + growth) ** index
                        units = max(0, round(rng.gauss(expected, expected * 0.15)))
                        # Net price is the list price after a 22% to 28% rebate.
                        net = round(units * price * rng.uniform(0.72, 0.78), 2)
                        sales.append((product_id, prescriber_id, month, units, net))
        conn.executemany("INSERT INTO prescribers VALUES (?, ?, ?, ?)", prescribers)
        conn.executemany("INSERT INTO monthly_sales VALUES (?, ?, ?, ?, ?)", sales)


def ensure_database(path: Path) -> Path:
    if not path.exists():
        create_database(path)
    return path


class QueryError(ValueError):
    """The query was refused or failed. The message is safe to show to the model."""


_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def _authorise(action: int, arg1: str | None, arg2: str | None, *_: Any) -> int:
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_READ and (arg1 or "").startswith("sqlite_"):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def run_query(path: Path, sql: str, max_rows: int = 100, timeout_s: float = 5) -> dict[str, Any]:
    """Run one SELECT written by a language model.

    The SQL is untrusted, so SQLite itself enforces the limits instead of a text filter:
    the file is opened read-only, an authoriser allows only reads, and slow queries are stopped.
    """
    deadline = time.monotonic() + timeout_s
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        conn.set_authorizer(_authorise)
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            cursor = conn.execute(sql)
            if cursor.description is None:
                raise QueryError("Only SELECT queries are allowed.")
            rows = cursor.fetchmany(max_rows + 1)
        except (sqlite3.Error, sqlite3.Warning) as exc:
            if time.monotonic() > deadline:
                raise QueryError(f"Query stopped after {timeout_s} seconds.") from exc
            raise QueryError(f"SQL error: {exc}") from exc
        return {
            "columns": [column[0] for column in cursor.description],
            "rows": [list(row) for row in rows[:max_rows]],
            "truncated": len(rows) > max_rows,
        }
