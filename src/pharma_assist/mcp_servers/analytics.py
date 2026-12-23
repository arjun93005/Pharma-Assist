"""MCP server for the company's own data: SQL queries and exact arithmetic.

It talks over stdio, so the app starts it as a child process and no port is opened.
"""

import ast
import asyncio
import math
import operator
from collections.abc import Callable
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from pharma_assist.config import get_settings
from pharma_assist.database import SCHEMA_SUMMARY, QueryError, ensure_database, run_query

mcp = FastMCP("analytics", log_level="WARNING")

_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def evaluate(expression: str) -> float:
    """Work out an arithmetic expression without `eval`, which could run any code."""

    def visit(node: ast.AST) -> float:
        match node:
            case ast.Expression():
                return visit(node.body)
            case ast.Constant(value=int() | float() as value) if not isinstance(value, bool):
                return value
            case ast.UnaryOp(op=ast.USub()):
                return -visit(node.operand)
            case ast.BinOp() if type(node.op) in _BINARY:
                left, right = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Pow) and abs(right) > 100:
                    raise ValueError("The exponent is too large.")
                return _BINARY[type(node.op)](left, right)
        raise ValueError("Use only numbers, brackets and + - * / **.")

    if len(expression) > 500:
        raise ValueError("The expression is too long.")
    try:
        result = visit(ast.parse(expression.strip(), mode="eval"))
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("This is not a valid arithmetic expression.") from exc
    except ArithmeticError as exc:
        raise ValueError(f"Cannot calculate this: {exc}.") from exc
    if isinstance(result, complex) or not math.isfinite(result):
        raise ValueError("The result is not a finite real number.")
    return result


@mcp.tool(
    description="Run one read-only SQLite SELECT on the sales database. Aggregate in SQL; "
    f"at most 100 rows are returned.\n\nSchema:\n{SCHEMA_SUMMARY}"
)
async def query_sales(sql: str) -> dict[str, Any]:
    path = ensure_database(get_settings().database_path)
    try:
        # sqlite3 blocks, so it runs in a thread and the server stays responsive.
        return await asyncio.to_thread(run_query, path, sql)
    except QueryError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def calculate(expression: str) -> float:
    """Calculate an arithmetic expression exactly, for example "(1250 - 980) / 980 * 100"."""
    try:
        return evaluate(expression)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


if __name__ == "__main__":
    mcp.run(transport="stdio")
