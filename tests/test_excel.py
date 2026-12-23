from openpyxl import load_workbook

from pharma_assist.database import run_query
from pharma_assist.excel import export_sales


def test_workbook_matches_the_database(make_settings, tmp_path):
    settings = make_settings()
    book = load_workbook(export_sales(settings, tmp_path / "sales.xlsx"))
    total = sum(row[4] for row in book["Data"].iter_rows(min_row=2, values_only=True))
    sql = "SELECT SUM(net_sales_usd) FROM monthly_sales"
    assert abs(total - run_query(settings.database_path, sql)["rows"][0][0]) < 5
    # The summary adds fixed rows of the trend sheet, so check that they are the right months.
    months = [cell.value for cell in book["Trend"]["A"]]
    assert (months[1], months[6]) == ("2025-01", "2025-06")
    assert (months[13], months[18]) == ("2026-01", "2026-06")
