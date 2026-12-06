"""Rebuild the database from the raw files, only for sources whose files changed.

Each source is fingerprinted (path, size and SHA-256 of every raw file). A source is rebuilt when
its fingerprint differs from the one stored on the last successful run; the daily table and views
are rebuilt whenever any source was. Everything is validated before anything is written, and the
writes happen in one transaction, so a failed run leaves the previous database untouched.
"""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from health_tracking import context, db, mfp, weight, zepp
from health_tracking.paths import ROOT
from health_tracking.validate import validate


@dataclass(frozen=True)
class Source:
    name: str
    raw_files: Callable[[], list[Path]]
    build: Callable[[], dict[str, pd.DataFrame]]


SOURCES = [
    Source("weight", weight.raw_files, weight.build),
    Source("mfp", mfp.raw_files, mfp.build),
    Source("zepp", zepp.raw_files, zepp.build),
    Source("context", context.raw_files, context.build),
]


def fingerprint(files: list[Path]) -> pd.DataFrame:
    rows = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        rows.append({"path": str(name), "size": path.stat().st_size, "sha256": digest})
    return pd.DataFrame(rows, columns=["path", "size", "sha256"]).sort_values("path", ignore_index=True)


def stored_fingerprint(con, source: str) -> pd.DataFrame | None:
    if not db.table_exists(con, "_sources"):
        return None
    df = con.execute("SELECT path, size, sha256 FROM _sources WHERE source = ? ORDER BY path", [source]).df()
    return df if len(df) else None


def has_changed(current: pd.DataFrame, stored: pd.DataFrame | None) -> bool:
    if stored is None:
        return True
    return not current.reset_index(drop=True).equals(stored.astype(current.dtypes.to_dict()).reset_index(drop=True))


def update(force: bool = False, log: Callable[[str], None] = print) -> dict[str, int]:
    """Run the pipeline; returns the row count of every table written."""
    current = {s.name: fingerprint(s.raw_files()) for s in SOURCES}

    with db.connect() as con:
        stale = [s for s in SOURCES if force or has_changed(current[s.name], stored_fingerprint(con, s.name))]
        if not stale and db.table_exists(con, "daily"):
            log("Nothing changed since the last run.")
            return {}

        # Build and validate every changed source before touching the database.
        built: dict[str, pd.DataFrame] = {}
        for source in stale:
            log(f"Building {source.name} ({len(current[source.name])} raw files)")
            for table, df in source.build().items():
                built[table] = validate(table, df)

        con.execute("BEGIN TRANSACTION")
        try:
            for table, df in built.items():
                db.write_table(con, table, df)
            db.run_sql_file(con, "daily.sql")
            validate("daily", con.sql("SELECT * FROM daily").df())
            db.run_sql_file(con, "views.sql")

            con.execute(
                "CREATE TABLE IF NOT EXISTS _sources "
                "(source VARCHAR, path VARCHAR, size BIGINT, sha256 VARCHAR, processed_at TIMESTAMP)"
            )
            now = datetime.now()
            for source in stale:
                con.execute("DELETE FROM _sources WHERE source = ?", [source.name])
                fp = current[source.name].assign(source=source.name, processed_at=now)
                con.register("fp", fp)
                con.execute("INSERT INTO _sources SELECT source, path, size, sha256, processed_at FROM fp")
                con.unregister("fp")
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

        counts = {t: len(df) for t, df in built.items()}
        counts["daily"] = con.execute("SELECT count(*) FROM daily").fetchall()[0][0]
    return counts


def status() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Row counts and date range per table, plus when each source was last processed."""
    with db.connect(read_only=True) as con:
        tables = con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_type = 'BASE TABLE' AND table_name NOT LIKE '\\_%' ESCAPE '\\' ORDER BY 1"
        ).fetchall()
        rows = []
        for (name,) in tables:
            cols = {c[0] for c in con.execute(f"DESCRIBE {name}").fetchall()}
            span = con.execute(f"SELECT min(date), max(date) FROM {name}").fetchall()[0] if "date" in cols else (None, None)
            rows.append({
                "table": name,
                "rows": con.execute(f"SELECT count(*) FROM {name}").fetchall()[0][0],
                "from": span[0],
                "to": span[1],
            })
        sources = con.sql(
            "SELECT source, count(*) AS raw_files, max(processed_at) AS processed_at FROM _sources GROUP BY 1 ORDER BY 1"
        ).df()
    return pd.DataFrame(rows), sources
