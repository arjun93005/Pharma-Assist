import pytest

from pharma_assist.database import QueryError, create_database, run_query


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "analytics.db"
    create_database(path)
    return path


def test_join_across_all_tables(database):
    result = run_query(
        database,
        "SELECT region, SUM(units) FROM monthly_sales JOIN prescribers USING (prescriber_id) "
        "JOIN territories USING (territory_id) GROUP BY region",
    )
    assert {row[0] for row in result["rows"]} == {"North", "South", "East", "West"}


def test_same_seed_gives_same_data(database, tmp_path):
    create_database(tmp_path / "copy.db")
    sql = "SELECT SUM(net_sales_usd), SUM(units) FROM monthly_sales"
    assert run_query(database, sql) == run_query(tmp_path / "copy.db", sql)


def test_long_results_are_cut_and_flagged(database):
    result = run_query(database, "SELECT * FROM monthly_sales", max_rows=10)
    assert len(result["rows"]) == 10
    assert result["truncated"]


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE products",
        "DELETE FROM products RETURNING *",
        "SELECT 1; DROP TABLE products",
        "ATTACH 'other.db' AS other",
        "PRAGMA writable_schema = 1",
        "SELECT * FROM sqlite_master",
        "SELECT load_extension('x')",
        "SELECT nothing FROM products",
        "",
    ],
)
def test_unsafe_or_broken_sql_is_refused(database, sql):
    with pytest.raises(QueryError):
        run_query(database, sql)
    assert run_query(database, "SELECT COUNT(*) FROM products")["rows"] == [[5]]


def test_endless_query_is_stopped(database):
    endless = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT COUNT(*) FROM r"
    with pytest.raises(QueryError, match="stopped"):
        run_query(database, endless, timeout_s=0.2)


def test_month_filter_uses_the_index(database):
    import sqlite3

    plan = (
        sqlite3.connect(database)
        .execute("EXPLAIN QUERY PLAN SELECT SUM(units) FROM monthly_sales WHERE month = '2026-01'")
        .fetchall()
    )
    assert "idx_sales_month" in plan[0][3]
