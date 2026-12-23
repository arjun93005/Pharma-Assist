"""PySpark batch job: clean raw sales rows and compute monthly trends per product and region.

    python -m pipelines.sales_trends --output data/trends

The demo data would fit in memory. Spark is used so the same job can run on a cluster.
"""

import argparse
import tempfile
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from pharma_assist.config import get_settings
from pharma_assist.database import ensure_database, run_query

SCHEMA = (
    "month STRING, product STRING, region STRING, prescriber_id INT, units INT, net_sales DOUBLE"
)
RAW_SQL = """
SELECT month, p.name, t.region, prescriber_id, units, net_sales_usd
FROM monthly_sales
JOIN products p USING (product_id)
JOIN prescribers USING (prescriber_id)
JOIN territories t USING (territory_id)
"""


def clean(raw: DataFrame) -> DataFrame:
    """Drop rows that are incomplete, negative or delivered twice."""
    return (
        raw.dropna()
        .where(F.col("month").rlike(r"^20\d\d-(0[1-9]|1[0-2])$"))
        .where((F.col("units") >= 0) & (F.col("net_sales") >= 0))
        .dropDuplicates(["month", "product", "prescriber_id"])
    )


def monthly_trends(sales: DataFrame) -> DataFrame:
    monthly = sales.groupBy("product", "region", "month").agg(
        F.sum("units").alias("units"),
        F.round(F.sum("net_sales"), 2).alias("net_sales"),
        F.count_distinct("prescriber_id").alias("prescribers"),
    )
    history = Window.partitionBy("product", "region").orderBy("month")
    previous = F.lag("net_sales").over(history)
    region_total = F.sum("net_sales").over(Window.partitionBy("region", "month"))
    return monthly.withColumns(
        {
            "net_sales_3m_avg": F.round(F.avg("net_sales").over(history.rowsBetween(-2, 0)), 2),
            "growth_pct": F.round(
                F.when(previous > 0, (F.col("net_sales") / previous - 1) * 100), 2
            ),
            "region_share_pct": F.round(F.col("net_sales") / region_total * 100, 2),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--input", help="CSV files; the demo database is used when left out")
    args = parser.parse_args()

    # On a cluster, spark-submit supplies the master, so only a local run needs the default.
    spark = SparkSession.builder.appName("sales-trends").getOrCreate()
    with tempfile.TemporaryDirectory() as folder:
        source = args.input
        if source is None:
            source = str(Path(folder) / "sales.csv")
            _write_demo_csv(Path(source))
        raw = spark.read.csv(source, schema=SCHEMA)
        trends = monthly_trends(clean(raw))
        trends.write.mode("overwrite").partitionBy("product").parquet(args.output)
    spark.read.parquet(args.output).orderBy("product", "region", "month").show(10)
    spark.stop()


def _write_demo_csv(path: Path) -> None:
    import csv

    database = ensure_database(get_settings().database_path)
    with path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(run_query(database, RAW_SQL, max_rows=1_000_000)["rows"])


if __name__ == "__main__":
    main()
