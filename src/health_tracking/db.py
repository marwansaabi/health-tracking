"""DuckDB access: one file, data/health.duckdb, with every table the pipeline builds."""

from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd

from health_tracking import paths

SQL_DIR = Path(__file__).parent / "sql"
DATE_COLUMNS = ("date", "week_monday", "start_date", "end_date")


@contextmanager
def connect(read_only: bool = False, path: Path | None = None):
    # DuckDB allows one writer or several readers per file, so connections are kept short.
    con = duckdb.connect(str(path or paths.db_path()), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def read(query_or_table: str, path: Path | None = None) -> pd.DataFrame:
    """Read a table name or a SQL query into pandas, closing the file right after."""
    sql = query_or_table if " " in query_or_table.strip() else f"SELECT * FROM {query_or_table}"
    with connect(read_only=True, path=path) as con:
        return con.sql(sql).df()


def write_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    """Replace a table with a DataFrame, storing calendar days as DATE rather than timestamps."""
    casts = ", ".join(f"CAST({c} AS DATE) AS {c}" for c in DATE_COLUMNS if c in df.columns)
    select = f"SELECT * REPLACE ({casts}) FROM df" if casts else "SELECT * FROM df"
    con.register("df", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS {select}")
    con.unregister("df")


def run_sql_file(con: duckdb.DuckDBPyConnection, filename: str) -> None:
    con.execute((SQL_DIR / filename).read_text(encoding="utf-8"))


def table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    query = "SELECT count(*) FROM information_schema.tables WHERE table_name = ?"
    return con.execute(query, [name]).fetchall()[0][0] > 0
