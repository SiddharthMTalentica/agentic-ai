"""A read-only SQLite tool for the sample products database."""

import json
import sqlite3
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

DATABASE_PATH = Path(__file__).with_name("sample_products.db")
SCOPE_GUIDANCE = (
    "This sample database contains only products "
    "(id, name, category, price). Only read-only SELECT queries are supported; "
    "the database cannot be changed through this tool. "
    "Example questions: Which product is cheapest? What products are outdoors?"
)

_PRODUCTS = (
    (1, "Notebook", "stationery", 4.50),
    (2, "Desk lamp", "home", 18.99),
    (3, "Water bottle", "outdoors", 12.50),
)
_ALLOWED_READ_ACTIONS = {sqlite3.SQLITE_SELECT}
_ALLOWED_FUNCTIONS = {
    "AVG",
    "COUNT",
    "LOWER",
    "MAX",
    "MIN",
    "ROUND",
    "SUM",
    "UPPER",
}
_ALLOWED_STATEMENTS = {"SELECT"}


class DatabaseQueryInput(BaseModel):
    sql: str = Field(
        description=(
            "One read-only SELECT statement on the products table. "
            "Only use columns id, name, category, and price."
        ),
        min_length=1,
        max_length=1000,
    )


class DatabaseQueryError(RuntimeError):
    """Raised when a sample database query cannot be run."""


def initialize_database(database_path: Path = DATABASE_PATH) -> None:
    """Create and seed the sample database if it does not exist."""
    if database_path.exists():
        return

    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            "CREATE TABLE products ("
            "id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
            "category TEXT NOT NULL, price REAL NOT NULL CHECK (price >= 0))"
        )
        connection.executemany(
            "INSERT INTO products (id, name, category, price) VALUES (?, ?, ?, ?)",
            _PRODUCTS,
        )
        connection.commit()
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def _authorize_sample_database(
    action: int,
    argument_one: str | None,
    argument_two: str | None,
    _database_name: str | None,
    _trigger_name: str | None,
) -> int:
    if action in _ALLOWED_READ_ACTIONS:
        return sqlite3.SQLITE_OK

    if action == sqlite3.SQLITE_READ and argument_one == "products":
        return sqlite3.SQLITE_OK

    if action == sqlite3.SQLITE_FUNCTION:
        function_name = (argument_two or argument_one or "").upper()
        if function_name in _ALLOWED_FUNCTIONS:
            return sqlite3.SQLITE_OK

    return sqlite3.SQLITE_DENY


def run_database_query(
    sql: str,
    database_path: Path = DATABASE_PATH,
) -> str:
    """Run one read-only SELECT statement on the sample products table."""
    statement = sql.strip()
    statement_type = statement.split(maxsplit=1)[0].upper() if statement else ""
    if statement_type not in _ALLOWED_STATEMENTS:
        raise DatabaseQueryError(
            f"Only read-only SELECT queries are supported. {SCOPE_GUIDANCE}"
        )

    initialize_database(database_path)
    connection = sqlite3.connect(
        f"{database_path.resolve().as_uri()}?mode=ro",
        uri=True,
    )
    connection.set_authorizer(_authorize_sample_database)

    try:
        cursor = connection.execute(statement)
        rows = cursor.fetchmany(11)
        output: dict[str, object] = {
            "rows": [
                dict(zip((column[0] for column in cursor.description), row))
                for row in rows[:10]
            ]
        }
        if len(rows) > 10:
            output["note"] = "Results limited to the first 10 rows."
        return json.dumps(output)
    except sqlite3.Error as error:
        raise DatabaseQueryError(
            f"Database query failed: {error}. {SCOPE_GUIDANCE}"
        ) from error
    finally:
        connection.close()


@tool(args_schema=DatabaseQueryInput)
def query_database(sql: str) -> str:
    """Run a read-only query on the local sample products SQLite database."""
    return run_database_query(sql)
