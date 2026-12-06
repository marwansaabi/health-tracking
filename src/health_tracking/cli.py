"""Command line: `uv run health <command>`."""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from health_tracking import db, demo, paths, pipeline, profile_zepp
from health_tracking.validate import ValidationFailed


def cmd_update(args) -> int:
    try:
        counts = pipeline.update(force=args.force)
    except ValidationFailed as err:
        print(f"\nValidation failed, database left unchanged.\n{err}", file=sys.stderr)
        return 1
    except FileNotFoundError as err:
        print(f"Missing raw data: {err}", file=sys.stderr)
        return 1
    for table, n in counts.items():
        print(f"  {table:<15} {n:>6} rows")
    return 0


def cmd_status(_args) -> int:
    if not paths.db_path().exists():
        print("No database yet: run `uv run health update`.")
        return 1
    tables, sources = pipeline.status()
    print(tables.to_string(index=False))
    print()
    print(sources.to_string(index=False))
    return 0


def cmd_sql(args) -> int:
    with pd.option_context("display.max_rows", 60, "display.width", 200, "display.max_columns", 30):
        print(db.read(args.query))
    return 0


def cmd_demo(args) -> int:
    """Generate the synthetic person into demo/ and build its database."""
    counts = demo.build(seed=args.seed)
    print(f"Synthetic data in {paths.DEMO_DIR}")
    for table, n in counts.items():
        print(f"  {table:<15} {n:>6} rows")
    return 0


def cmd_profile_zepp(args) -> int:
    sys.argv = ["profile_zepp", *([str(args.export_dir)] if args.export_dir else [])]
    profile_zepp.main()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="health", description="Personal health data pipeline")
    parser.add_argument("--demo", action="store_true", help="work on the synthetic data in demo/ instead of data/")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="generate a synthetic person in demo/ and build its database")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("update", help="rebuild the database from data/raw (only changed sources)")
    p.add_argument("--force", action="store_true", help="rebuild every source")
    p.set_defaults(func=cmd_update)

    sub.add_parser("status", help="tables, date ranges and last processing time").set_defaults(func=cmd_status)

    p = sub.add_parser("sql", help="run a SQL query (or a table name) against the database")
    p.add_argument("query")
    p.set_defaults(func=cmd_sql)

    p = sub.add_parser("profile-zepp", help="profile every CSV of a Zepp export")
    p.add_argument("export_dir", nargs="?", type=Path)
    p.set_defaults(func=cmd_profile_zepp)

    args = parser.parse_args()
    if args.demo:
        os.environ["HEALTH_DATA_DIR"] = str(paths.DEMO_DIR)
    sys.exit(args.func(args))
