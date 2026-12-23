"""Exports the sales data to an Excel workbook whose summary uses live formulas."""

from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from pharma_assist.config import Settings
from pharma_assist.database import ensure_database, run_query

MONTHLY_SQL = """
SELECT month, name AS product, region, SUM(units) AS units, ROUND(SUM(net_sales_usd), 2) AS net
FROM monthly_sales
JOIN products USING (product_id)
JOIN prescribers USING (prescriber_id)
JOIN (SELECT territory_id, region FROM territories) USING (territory_id)
GROUP BY month, product, region
ORDER BY month, product, region
"""


def export_sales(settings: Settings, output: Path) -> Path:
    database = ensure_database(settings.database_path)
    rows = run_query(database, MONTHLY_SQL, max_rows=100_000)["rows"]
    products = sorted({row[1] for row in rows})
    months = sorted({row[0] for row in rows})

    book = Workbook()
    summary, trend, data = book.active, book.create_sheet("Trend"), book.create_sheet("Data")
    summary.title = "Summary"

    data.append(["Month", "Product", "Region", "Units", "Net sales (USD)"])
    for row in rows:
        data.append(row)
    data.auto_filter.ref = data.dimensions

    trend.append(["Month", *products])
    for line, month in enumerate(months, start=2):
        trend.cell(line, 1, month)
        for column in range(2, len(products) + 2):
            product = f"{get_column_letter(column)}$1"
            trend.cell(
                line, column, f"=SUMIFS(Data!$E:$E,Data!$A:$A,$A{line},Data!$B:$B,{product})"
            )
    chart = LineChart()
    chart.title, chart.height, chart.width = "Net sales by month (USD)", 9, 20
    last = len(months) + 1
    chart.add_data(
        Reference(trend, min_col=2, max_col=len(products) + 1, min_row=1, max_row=last),
        titles_from_data=True,
    )
    chart.set_categories(Reference(trend, min_col=1, min_row=2, max_row=last))
    chart.x_axis.delete = chart.y_axis.delete = False
    trend.add_chart(chart, f"{get_column_letter(len(products) + 3)}2")

    # The first half of each year is compared because the data ends in June 2026.
    summary.append(["Product", "Jan-Jun 2025 (USD)", "Jan-Jun 2026 (USD)", "Change", "2026 share"])
    total = len(products) + 2
    for line, product in enumerate(products, start=2):
        column = get_column_letter(products.index(product) + 2)
        summary.append(
            [
                product,
                f"=SUM(Trend!{column}2:{column}7)",
                f"=SUM(Trend!{column}14:{column}19)",
                f"=C{line}/B{line}-1",
                f"=C{line}/C${total}",
            ]
        )
    end = total - 1
    summary.append(
        [
            "Total",
            f"=SUM(B2:B{end})",
            f"=SUM(C2:C{end})",
            f"=C{total}/B{total}-1",
            f"=SUM(E2:E{end})",
        ]
    )
    summary.append([])
    summary.append(["All companies, products and figures are fictional."])

    for sheet in book:
        sheet.freeze_panes = "A2"
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for column in range(1, sheet.max_column + 1):
            sheet.column_dimensions[get_column_letter(column)].width = 20
    for cell in summary[total]:
        cell.font = Font(bold=True)
    for sheet, columns, style in [
        (summary, "BC", "#,##0"), (summary, "DE", "0.0%"), (trend, "BCDEF", "#,##0"),
        (data, "DE", "#,##0"),
    ]:  # fmt: skip
        for letter in columns:
            for cell in sheet[letter][1:]:
                cell.number_format = style
    book.save(output)
    return output
