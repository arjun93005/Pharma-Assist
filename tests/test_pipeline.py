import pytest

pytest.importorskip("pyspark", reason="needs the spark extra and Java")

from pipelines.sales_trends import SCHEMA, clean, monthly_trends
from pyspark.sql import SparkSession


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield session
    session.stop()


def test_bad_rows_are_removed(spark):
    good = ("2025-01", "A", "North", 1, 5, 50.0)
    bad = [
        good,  # duplicate
        ("2025-13", "A", "North", 2, 5, 50.0),
        ("2025-01", "A", "North", 3, -1, 50.0),
        ("2025-01", None, "North", 4, 5, 50.0),
    ]
    assert clean(spark.createDataFrame([good, *bad], SCHEMA)).count() == 1


def test_trends(spark):
    rows = [
        ("2025-01", "A", "North", 1, 1, 60.0),
        ("2025-01", "A", "North", 2, 1, 40.0),
        ("2025-01", "B", "North", 3, 1, 300.0),
        ("2025-02", "A", "North", 1, 1, 150.0),
    ]
    trends = monthly_trends(spark.createDataFrame(rows, SCHEMA))
    first, second = trends.where("product = 'A'").orderBy("month").collect()
    assert (first.net_sales, first.prescribers, first.growth_pct) == (100, 2, None)
    assert first.region_share_pct == 25
    assert (second.growth_pct, second.net_sales_3m_avg) == (50, 125)
